"""The program that ``SSHTrainer`` sends over SSH, which schedules and follows its jobs on the machine they run on.

The program runs there with that machine's ``python3`` alone, so it imports nothing but the standard
library. The trainer sends its settings ahead of the program on standard input, as ``SETTINGS``, a
JSON string, so that they never show in a process's arguments, and the program's one argument is the
action. ``status`` reads every job's state, starts waiting jobs on free GPUs, oldest first, and
prints where each job is, and ``check`` prints what the machine has of the folders, tools, and GPUs
that jobs need. The program mirrors ``LocalTrainer``'s claim and states (see
``ai_functions.experimental.jit.decision.trainers``).

``SSHServing`` (see ``ai_functions.experimental.jit.decision.ssh_serving``) sends the program too, with the server
that an action is about in the settings' ``server``. ``serve_start`` starts a decision server,
detached, on the highest GPU that no process, job, or other server uses, and on a free port of
127.0.0.1. ``serve_status`` says whether servers run, with the end of their output, and
``serve_stop`` stops them. Each server's folder is ``<remote_root>/servers/<name>``, and jobs are
never started on a server's GPU.
"""

import contextlib
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid

# The machine's python3 may be older than this package's Python, so this file uses only what
# Python 3.7 has, such as datetime.timezone.utc, and no newer syntax.
from datetime import datetime, timezone

UTC_ZONE = timezone.utc  # noqa: UP017

config: dict = {}
root = ""

CLAIMS_LOCK = ".claims.lock"
"""The file in the remote root that every start locks while it chooses its GPUs and port and claims them."""


@contextlib.contextmanager
def claims_locked():
    """Hold the machine's lock on choosing and claiming GPUs and ports, until the block ends.

    Starts that run at once, such as two servers' or a server's and a job's, from this process or
    another one, then never choose the same free GPU or port, since each one's claim is written
    before the next one chooses.
    """
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, CLAIMS_LOCK), "a", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


def read(path, default=None):
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()
    except OSError:
        return default


def record_of(path):
    try:
        value = json.loads(read(path, ""))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def process_started(pid):
    try:
        result = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def alive(pid, started):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    now = process_started(pid)
    return started is None or now is None or now == started


def tail(folder):
    text = read(os.path.join(folder, config["log_file"]))
    return None if text is None else "\n".join(text.splitlines()[-config["log_tail"] :])


def has_reports(folder):
    return os.path.exists(os.path.join(folder, "adapter", "decision_calibration.json")) and os.path.exists(
        os.path.join(folder, "reports", "adapter_heldout.json")
    )


def state(folder):
    exit_text = read(os.path.join(folder, config["exit_file"]))
    if exit_text is not None:
        text = exit_text.strip()
        if text == "0":
            if has_reports(folder):
                return {"status": "done"}
            return {
                "status": "failed",
                "reason": "it ended without the reports the acceptance check reads",
                "log_tail": tail(folder),
            }
        if not text.lstrip("-").isdigit():
            return {"status": "failed", "reason": "its process could not be started", "log_tail": tail(folder)}
        return {"status": "failed", "reason": f"its commands exited with status {text}", "log_tail": tail(folder)}
    started_path = os.path.join(folder, config["started_file"])
    if os.path.exists(started_path):
        record = record_of(started_path)
        if "pid" not in record:
            claimed = record.get("claimed_at")
            if isinstance(claimed, str):
                waited = (datetime.now(UTC_ZONE) - datetime.fromisoformat(claimed)).total_seconds()
            else:
                waited = datetime.now(UTC_ZONE).timestamp() - os.stat(started_path).st_mtime
            if waited < config["start_grace"]:
                return {"status": "running", "devices": record.get("devices", [])}
            return {
                "status": "failed",
                "reason": "it was claimed, but its process never started",
                "log_tail": tail(folder),
            }
        if alive(record["pid"], record.get("process_started")):
            return {"status": "running", "devices": record.get("devices", [])}
        stop_container(folder)
        return {
            "status": "failed",
            "reason": "its process ended without recording how (it was killed, or the machine restarted)",
            "log_tail": tail(folder),
        }
    return {"status": "waiting"}


def claim(path, text):
    draft = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(draft, "w", encoding="utf-8") as file:
        file.write(text)
    try:
        os.link(draft, path)
        return True
    except FileExistsError:
        return False
    except OSError:
        pass
    finally:
        os.unlink(draft)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(text)
    return True


def write_atomically(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as file:
        file.write(text)
    os.replace(path + ".tmp", path)


def _quote(word):
    return shlex.quote(str(word))


def hf_home():
    """Return this machine's Hugging Face folder (its login token and download cache), as the Hub's tools find it."""
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "huggingface")


def job_mounts(folder):
    """Return the folders a job's container needs, and only those (see ``mounts_for``)."""
    return mounts_for(record_of(os.path.join(folder, "job.json")).get("base_model", {}).get("folder"))


def mounts_for(base):
    """Return the folders a container needs, and only those.

    A container gets the job folders' root, HMF's folder, the models' folder, the base model's folder
    (read-only, when it is elsewhere), the Hugging Face folder, and the folders the settings add,
    except any that another of these already holds.
    """
    writable = [config["remote_root"], config["hmf_dir"], config["models_root"], hf_home(), *config["mounts"]]
    for path in writable:
        os.makedirs(path, exist_ok=True)
    mounts = [(path, "rw") for path in writable]
    if base and not os.path.realpath(base).startswith(os.path.realpath(config["models_root"]) + os.sep):
        mounts.append((base, "ro"))
    kept = []
    for path, mode in sorted(mounts, key=lambda item: len(item[0])):
        if not any(path == other or path.startswith(other.rstrip("/") + "/") for other, _ in kept):
            kept.append((path, mode))
    return kept


def run_script(folder, devices):
    training, job, log, exit_file = (
        config["hmf_dir"],
        folder,
        os.path.join(folder, config["log_file"]),
        os.path.join(folder, config["exit_file"]),
    )
    prefix = " ".join(_quote(word) for word in config["prefix"])
    commands = f"{prefix} bash {_quote(job + '/commands.sh')}".strip()
    if config["image"]:
        base = record_of(os.path.join(job, "job.json")).get("base_model", {}).get("folder") or ""
        owned = [job, *([base] if base.startswith(config["models_root"] + "/") else [])]
        run = in_container(container_name(job), devices, commands, base or None, owned)
    else:
        path = f'PATH={_quote(config["env"] + "/bin")}:"$PATH" ' if config["env"] else ""
        # CUDA numbers GPUs fastest first unless told otherwise, and nvidia-smi, which found them
        # free, numbers them in bus order. Docker's --gpus takes nvidia-smi's numbers, so only a job
        # without a container needs CUDA_DEVICE_ORDER. The settings' variables come from the
        # wrapper's environment.
        order = "CUDA_DEVICE_ORDER=PCI_BUS_ID "
        run = f"{path}{order}{config['devices_variable']}={_quote(','.join(devices))} {commands}"
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "# Runs this job's commands on this machine, and records their exit code, atomically, when they end.",
            f"cd {_quote(training)}",
            f"{run} > {_quote(log)} 2>&1",
            "code=$?",
            f'echo "$code" > {_quote(exit_file)}.tmp && mv {_quote(exit_file)}.tmp {_quote(exit_file)}',
            "",
        ]
    )


def in_container(name, devices, commands, base, owned):
    """Return the ``docker run`` command that runs commands in a container of the image, on some GPUs.

    The container installs HMF first (``install``), one container at a time, since containers share
    HMF's build files. Since the container runs as root, it hands what it wrote in the mounted folders
    (the folders in ``owned``, HMF's build metadata and install lock, and its downloads in the Hugging
    Face folder) back to this machine's user, however it ends. In the Hugging Face folder, which
    other users may share, only the files root owns are handed back.
    """
    training = config["hmf_dir"]
    lock = _quote(os.path.join(training, config["install_lock"]))
    owner = f"{os.getuid()}:{os.getgid()}"
    # The exit trap keeps the commands' own exit code, and never fails itself, under set -e or not.
    give_back = (
        "code=$?; "
        + (f"chown -R {owner} {' '.join(_quote(path) for path in owned)} 2>/dev/null || true; " if owned else "")
        + f"chown -R {owner} {lock} {_quote(training)}/*.egg-info {_quote(training)}/src/*.egg-info 2>/dev/null"
        " || true; "
        f"find {_quote(hf_home())} -user 0 -exec chown -h {owner} {{}} + 2>/dev/null || true; "
        'exit "$code"'
    )
    install = f"{{ flock 9 2>/dev/null || true; {config['install']}; }} 9> {lock}; " if config["install"] else ""
    inner = f"trap {_quote(give_back)} EXIT; set -e; {install}{commands}"
    mounts = " ".join(f"-v {_quote(path + ':' + path + ':' + mode)}" for path, mode in mounts_for(base))
    # Only the variables' names are written, and docker takes their values from its own environment,
    # which the wrapper's process is given (see wrapper_environment), so that no value, such as a Hub
    # token, is in the script's text or in a process's arguments.
    settings = " ".join(f"-e {_quote(name)}" for name in container_variables())
    gpus = _quote('"device=' + ",".join(devices) + '"') if devices else ""
    return (
        f"docker run --rm --name {_quote(name)} --network host --ipc=host "
        + (f"--gpus {gpus} " if gpus else "")
        + f"{mounts} {settings} -w {_quote(training)} {_quote(config['image'])} bash -c {_quote(inner)}"
    )


def container_variables():
    """Return a container's variable names, namely the settings' own, ``HF_HOME``, and ``HF_TOKEN`` when it is set."""
    names = [*config["environment"], "HF_HOME"]
    if os.environ.get("HF_TOKEN") and "HF_TOKEN" not in names:
        names.append("HF_TOKEN")
    return names


def wrapper_environment():
    """Return the environment a wrapper runs in, which is this machine's, plus the settings' variables and HF_HOME."""
    return {**os.environ, **config["environment"], "HF_HOME": hf_home()}


def write_wrapper(path, text):
    """Write a wrapper that only this machine's user can read, since it names the job's or server's settings."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
    os.chmod(path, 0o700)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(text)


def container_name(folder):
    return "jit-" + os.path.basename(folder)


def stop_container(folder):
    """Remove a job's container, once, when its process died without an exit code.

    A killed ``docker run`` leaves its container running, holding its GPUs and writing to its folder.
    """
    mark = os.path.join(folder, config["cleaned_file"])
    if not config["image"] or os.path.exists(mark):
        return
    try:
        subprocess.run(["docker", "rm", "-f", container_name(folder)], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return
    with open(mark, "w", encoding="utf-8") as file:
        file.write("")


def start(folder, devices):
    started_path = os.path.join(folder, config["started_file"])
    claimed = {"claimed_at": datetime.now(UTC_ZONE).isoformat(), "devices": devices}
    if not claim(started_path, json.dumps(claimed)):
        return
    wrapper = os.path.join(folder, config["wrapper_file"])
    write_wrapper(wrapper, run_script(folder, devices))
    try:
        process = subprocess.Popen(
            ["bash", wrapper],
            cwd=folder,
            env=wrapper_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        with open(os.path.join(folder, config["log_file"]), "w", encoding="utf-8") as file:
            file.write(f"the job's process could not be started ({error})\n")
        write_atomically(os.path.join(folder, config["exit_file"]), "start failed\n")
        return
    write_atomically(
        started_path,
        json.dumps(
            {
                **claimed,
                "pid": process.pid,
                "process_started": process_started(process.pid),
                "started_at": datetime.now(UTC_ZONE).isoformat(),
            }
        ),
    )


def gpu_count():
    if config["gpus_total"]:
        return config["gpus_total"]
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in result.stdout.splitlines() if line.startswith("GPU "))


def busy_gpus():
    """Return the GPUs that a process uses, by index, whoever runs it, or none when nvidia-smi cannot tell.

    Leaving these GPUs out of the free ones keeps jobs from sharing a GPU with another user's work, or
    with a container left running.
    """

    def query(*fields):
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-{fields[0]}={fields[1]}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []

    index_of = {}
    for line in query("gpu", "index,uuid"):
        index, _, uuid_ = line.partition(",")
        index_of[uuid_.strip()] = index.strip()
    return {index_of[uuid_] for uuid_ in query("compute-apps", "gpu_uuid") if uuid_ in index_of}


def status():
    """Start waiting jobs on free GPUs, oldest first, and say where each job is.

    Returns:
        Each job's state, by its folder's name, with its ``status`` (``waiting``, ``running``,
        ``done``, or ``failed``), the ``devices`` of a running job, and the ``reason`` and
        ``log_tail`` of a failed one.
    """
    with claims_locked():
        folders = sorted(os.path.join(root, name) for name in os.listdir(root)) if os.path.isdir(root) else []
        jobs = {f: state(f) for f in folders if os.path.exists(os.path.join(f, config["queued_file"]))}
        running = [s for s in jobs.values() if s["status"] == "running"]
        used = {device for s in running for device in s.get("devices", [])} | serving_devices()
        free = [str(n) for n in range(gpu_count()) if str(n) not in used]
        if any(s["status"] == "waiting" for s in jobs.values()):
            busy = busy_gpus()
            free = [device for device in free if device not in busy]
        waiting = sorted(
            (f for f, s in jobs.items() if s["status"] == "waiting"),
            key=lambda f: read(os.path.join(f, config["queued_file"]), ""),
        )
        slots = config["max_jobs"] - len(running)
        for folder in waiting:
            if slots <= 0 or len(free) < config["gpus_per_job"]:
                break
            devices, free = free[: config["gpus_per_job"]], free[config["gpus_per_job"] :]
            start(folder, devices)
            jobs[folder] = state(folder)
            slots -= 1
    return {os.path.basename(folder): s for folder, s in jobs.items()}


LOOPBACK = "127.0.0.1"
SERVER_RECORD = "server.json"


def server_folder(name):
    return os.path.join(root, "servers", name)


def server_container(name):
    return "jit-serve-" + name


def confirmed(pid, started):
    """Return whether a process runs with the start time recorded for it, so that it may be signaled."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return started is not None and process_started(pid) == started


def server_state(name):
    """Return whether a server runs, on which port and GPUs, and the end of its output."""
    folder = server_folder(name)
    record = record_of(os.path.join(folder, SERVER_RECORD))
    found = {
        "running": False,
        "port": record.get("port"),
        "devices": record.get("devices", []),
        "log_tail": tail(folder),
    }
    # A server that is not running last showed life when it exited, or else when its log last changed.
    for last in (config["exit_file"], config["log_file"]):
        try:
            found["ended_at"] = datetime.fromtimestamp(
                os.path.getmtime(os.path.join(folder, last)), UTC_ZONE
            ).isoformat()
            break
        except OSError:
            continue
    exit_text = read(os.path.join(folder, config["exit_file"]))
    if exit_text is not None:
        return {**found, "reason": f"the server exited with status {exit_text.strip()}"}
    if "pid" not in record:
        # A claim whose process is being started holds its GPU and port, as a claimed job does.
        claimed = record.get("claimed_at")
        if isinstance(claimed, str):
            waited = (datetime.now(UTC_ZONE) - datetime.fromisoformat(claimed)).total_seconds()
            if waited < config["start_grace"]:
                return {**found, "running": True, "starting": True}
        return {**found, "reason": "it was not started"}
    if alive(record["pid"], record.get("process_started")):
        return {**found, "running": True}
    return {**found, "reason": "its process ended without recording how (it was killed, or the machine restarted)"}


def serving_devices():
    """Return the GPUs that running servers hold."""
    folder = os.path.join(root, "servers")
    names = os.listdir(folder) if os.path.isdir(folder) else []
    held = set()
    for name in names:
        found = server_state(name)
        if found["running"]:
            held.update(found["devices"])
    return held


def free_gpu():
    """Return the highest GPU that no process, running job, or running server uses, or ``None``."""
    used = serving_devices()
    folders = sorted(os.path.join(root, name) for name in os.listdir(root)) if os.path.isdir(root) else []
    for folder in folders:
        if os.path.exists(os.path.join(folder, config["queued_file"])):
            found = state(folder)
            if found["status"] == "running":
                used.update(found.get("devices", []))
    used.update(busy_gpus())
    free = [str(n) for n in reversed(range(gpu_count())) if str(n) not in used]
    return free[0] if free else None


def free_port():
    """Return the first port of the server's range that no running server holds, and that nothing listens on."""
    folder = os.path.join(root, "servers")
    names = os.listdir(folder) if os.path.isdir(folder) else []
    held = {found["port"] for found in map(server_state, names) if found["running"]}
    first, last = config["server"]["ports"]
    for port in range(first, last + 1):
        if port in held:
            continue
        # A port is held when something accepts a connection on it, and otherwise free if it binds as
        # a server's own listener does, so that a port that only closed lately counts as free.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            if probe.connect_ex((LOOPBACK, port)) == 0:
                continue
        finally:
            probe.close()
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOOPBACK, port))
        except OSError:
            continue
        finally:
            probe.close()
        return port
    return None


def serve_script(name, devices, port):
    """Return the wrapper that runs a server, in the image's container or the HMF environment, and records its end."""
    server = config["server"]
    folder = server_folder(name)
    words = ["hmf", "decision-serve", server["base"], "--adapter_name_or_path", server["adapter"]]
    words += ["--host", LOOPBACK, "--port", str(port), "--strict_window"]
    words += ["--cuda_graphs"] if server["cuda_graphs"] else []
    command = " ".join(_quote(word) for word in [*config["prefix"], *words])
    if config["image"]:
        run = in_container(server_container(name), devices, command, server["base"], [])
    else:
        path = f'PATH={_quote(config["env"] + "/bin")}:"$PATH" ' if config["env"] else ""
        run = f"{path}CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={_quote(','.join(devices))} {command}"
    exit_file = os.path.join(folder, config["exit_file"])
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "# Runs this decision server on this machine, and records its exit code, atomically, when it ends.",
            f"cd {_quote(config['hmf_dir'])}",
            f"{run} > {_quote(os.path.join(folder, config['log_file']))} 2>&1",
            "code=$?",
            f'echo "$code" > {_quote(exit_file)}.tmp && mv {_quote(exit_file)}.tmp {_quote(exit_file)}',
            "",
        ]
    )


def serve_start():
    """Start the settings' server, unless it runs already, and say where it runs, or why it cannot.

    Returns:
        The server's ``name`` and its state, which says whether it is ``running``, on which ``port``
        and ``devices``, with the ``log_tail`` of its output, and the ``reason`` when it is not
        running, or else an ``error`` that says why it cannot start.
    """
    name = config["server"]["name"]
    folder = server_folder(name)
    found = server_state(name)
    if found["running"]:
        return {"name": name, **found}
    os.makedirs(folder, exist_ok=True)
    for stale in (config["exit_file"], SERVER_RECORD, config["log_file"]):
        if os.path.exists(os.path.join(folder, stale)):
            os.unlink(os.path.join(folder, stale))
    record_path = os.path.join(folder, SERVER_RECORD)
    # A claim holds its GPU and port (see server_state), so the lock is held until the claim is written.
    with claims_locked():
        device = free_gpu()
        if device is None:
            return {"name": name, "error": "no GPU is free (every one runs a job, a server, or another process)"}
        port = free_port()
        if port is None:
            first, last = config["server"]["ports"]
            return {"name": name, "error": f"no port from {first} to {last} is free on {LOOPBACK}"}
        claimed = {"claimed_at": datetime.now(UTC_ZONE).isoformat(), "port": port, "devices": [device]}
        if not claim(record_path, json.dumps(claimed)):
            return {"name": name, **server_state(name)}
    wrapper = os.path.join(folder, "serve.sh")
    write_wrapper(wrapper, serve_script(name, [device], port))
    try:
        process = subprocess.Popen(
            ["bash", wrapper],
            cwd=folder,
            env=wrapper_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        os.unlink(record_path)
        return {"name": name, "error": f"the server's process could not be started ({error})"}
    started = process_started(process.pid)
    write_atomically(record_path, json.dumps({**claimed, "pid": process.pid, "process_started": started}))
    return {"name": name, **server_state(name)}


def serve_status():
    """Say whether each of the settings' servers runs, with the end of its output.

    Returns:
        Each server's state, by its name, as ``serve_start`` gives it.
    """
    return {name: server_state(name) for name in config["server"]["names"]}


def serve_stop():
    """Stop the settings' servers by removing their containers, or ending their processes when they are confirmed.

    Returns:
        ``stopped`` for each server, by its name.
    """
    stopped = {}
    for name in config["server"]["names"]:
        folder = server_folder(name)
        record = record_of(os.path.join(folder, SERVER_RECORD))
        if config["image"]:
            try:
                subprocess.run(["docker", "rm", "-f", server_container(name)], capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                pass
        if "pid" in record and confirmed(record["pid"], record.get("process_started")):
            try:
                os.killpg(record["pid"], signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            deadline = time.monotonic() + 10
            while confirmed(record["pid"], record.get("process_started")) and time.monotonic() < deadline:
                time.sleep(0.1)
            if confirmed(record["pid"], record.get("process_started")):
                try:
                    os.killpg(record["pid"], signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if os.path.exists(os.path.join(folder, SERVER_RECORD)):
            os.unlink(os.path.join(folder, SERVER_RECORD))
        stopped[name] = "stopped"
    return stopped


def check():
    """Say what the machine has of the folders, tools, and GPUs that jobs need.

    Returns:
        Whether the machine has each folder and tool, by its name (``hmf_dir``, ``remote_root``,
        ``rsync``, and either ``docker`` and ``image`` or ``hmf``), and ``gpus``, its number of GPUs.
    """
    found = {}
    found["hmf_dir"] = os.path.isdir(os.path.join(config["hmf_dir"], "scripts")) and os.path.isdir(
        os.path.join(config["hmf_dir"], "src", "hmf")
    )
    try:
        os.makedirs(root, exist_ok=True)
        probe = os.path.join(root, ".write_check")
        with open(probe, "w") as file:
            file.write("")
        os.unlink(probe)
        found["remote_root"] = True
    except OSError:
        found["remote_root"] = False

    def runs(*command):
        try:
            return subprocess.run(list(command), capture_output=True, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    found["rsync"] = runs("rsync", "--version")
    found["gpus"] = gpu_count()
    if config["image"]:
        found["docker"] = runs("docker", "info")
        found["image"] = runs("docker", "image", "inspect", config["image"])
    else:
        hmf = os.path.join(config["env"], "bin", "hmf") if config["env"] else None
        found["hmf"] = os.access(hmf, os.X_OK) if hmf else runs("sh", "-c", "command -v hmf")
    return found


def main() -> None:
    global config, root
    # The settings come with the program, on its standard input (SETTINGS, which the sender puts
    # before it), and not as an argument, which any user of the machine could read in ps.
    config = json.loads(globals()["SETTINGS"])
    root = config["remote_root"]
    actions = {
        "check": check,
        "status": status,
        "serve_start": serve_start,
        "serve_status": serve_status,
        "serve_stop": serve_stop,
    }
    print(json.dumps(actions[sys.argv[1]]()))


if __name__ == "__main__":
    main()
