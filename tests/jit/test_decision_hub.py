"""Resolving a base decision model's revision on the Hub to its commit, and telling what kind of model it is."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ai_functions.experimental.jit.decision.hub import (
    HMF,
    STRANDS_V1,
    STRANDS_V2,
    HubError,
    HubModel,
    hub_token,
    kind_of,
    resolve,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
BASE_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
V2_FILES = ["config.json", "decision_config.json", "model.safetensors", "readout.safetensors", "tokenizer.json"]
V1_FILES = ["strands_decider_config.json", "head.safetensors", "lora/adapter_model.safetensors", "tokenizer.json"]
HMF_FILES = ["config.json", "decision_prompt.json", "model.safetensors", "tokenizer.json"]


class StubHub:
    """A Hub on 127.0.0.1 whose model API replies with a set status and body, and records each request."""

    def __init__(self):
        self.requests = []
        self.downloads = []
        self.file_reads = []
        self.status = 200
        self.download_status = 302
        self.body = {"sha": COMMIT, "siblings": [{"rfilename": name} for name in V2_FILES]}
        # The base model a v1 checkpoint names, and what the Hub says about it.
        self.v1_config = {"base_model": "Qwen/base-model"}
        self.provenance = None
        self.base_info = {"sha": BASE_COMMIT, "gated": False, "siblings": [{"rfilename": "config.json"}]}
        self.base_status = 200
        self.base_download_status = 302
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_HEAD(self):
                stub.downloads.append((self.path, self.headers.get("Authorization")))
                status = stub.base_download_status if self.path.startswith("/Qwen/") else stub.download_status
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                if "/resolve/" in self.path:
                    stub.file_reads.append(self.path)
                    name = self.path.rsplit("/", 1)[1]
                    content = stub.provenance if name == "provenance.json" else stub.v1_config
                    self.reply(200 if content is not None else 404, content or {})
                    return
                stub.requests.append((self.path, self.headers.get("Authorization")))
                if self.path.startswith("/api/models/Qwen/"):
                    self.reply(stub.base_status, stub.base_info)
                    return
                self.reply(stub.status, stub.body)

            def reply(self, status, body):
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def files(self, names, gated=False):
        self.body = {"sha": COMMIT, "gated": gated, "siblings": [{"rfilename": name} for name in names]}

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture(autouse=True)
def no_token_of_this_machine(monkeypatch, tmp_path):
    """Keep the tests from reading a real token by unsetting HF_TOKEN and moving the token file into the test folder."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))


@pytest.fixture
def hub(monkeypatch):
    stub = StubHub()
    monkeypatch.setenv("HF_ENDPOINT", stub.url)
    yield stub
    stub.close()


def test_revision_is_resolved_to_its_commit(hub):
    model = resolve("StrandsAgents/strands-decider-E2B-gemma4-v2-2611")
    assert model == HubModel("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "main", COMMIT, STRANDS_V2)
    assert model.pinned == f"StrandsAgents/strands-decider-E2B-gemma4-v2-2611@{COMMIT}"
    assert hub.requests == [("/api/models/StrandsAgents/strands-decider-E2B-gemma4-v2-2611/revision/main", None)]


def test_revision_with_slash_is_sent_as_one_part_of_path(hub):
    resolve("org/model", "refs/pr/3")
    assert hub.requests[0][0] == "/api/models/org/model/revision/refs%2Fpr%2F3"


@pytest.mark.parametrize(
    ("files", "kind"),
    [
        (V2_FILES, STRANDS_V2),
        (V1_FILES, STRANDS_V1),
        (["hobson_config.json", "head.safetensors"], STRANDS_V1),
        (["strands_decider_config.json", "slot_head.pt", "tokenizer.json"], STRANDS_V1),
        (["hobson_config.json", "slot_head.pt"], STRANDS_V1),
        (HMF_FILES, HMF),
        (V2_FILES + ["decision_prompt.json"], STRANDS_V2),
    ],
)
def test_kind_of_model_comes_from_its_files(hub, files, kind):
    hub.files(files)
    assert resolve("org/model").kind == kind
    assert kind_of(set(files)) == kind


@pytest.mark.parametrize(
    "files",
    [
        ["config.json", "model.safetensors", "tokenizer.json"],
        ["head.safetensors"],
        ["slot_head.pt"],
        ["strands_decider_config.json"],
        ["decision_config.json"],
        ["decision_prompt.json"],
        [],
    ],
)
def test_model_hmf_cannot_train_is_refused(hub, files):
    hub.files(files)
    with pytest.raises(HubError, match="is neither an HMF decision model .* so HMF cannot train it"):
        resolve("org/model")


def test_token_is_sent_when_it_is_set(hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    resolve("org/model")
    assert hub.requests[0][1] == "Bearer hf_secret"


@pytest.mark.parametrize(
    ("status", "token", "message"),
    [
        (401, None, "refused access to org/model \\(401\\), so set HF_TOKEN, or log in, if it is private"),
        (403, "hf_x", "refused access to org/model \\(403\\), since the token does not give access to it"),
        (404, None, "has no model org/model at the revision 'main'"),
        (500, None, "replied to org/model with status 500"),
    ],
)
def test_refusal_or_failure_of_hub_is_explained_in_error(hub, monkeypatch, status, token, message):
    if token:
        monkeypatch.setenv("HF_TOKEN", token)
    hub.status = status
    with pytest.raises(HubError, match=message):
        resolve("org/model")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"not json", "is not JSON"),
        ({"siblings": []}, "has no commit"),
        ({"sha": "abc123", "siblings": []}, "has no commit"),
        ({"sha": "0" * 40 + "\n", "siblings": []}, "has no commit"),
        (["a", "list"], "has no commit"),
    ],
)
def test_reply_without_commit_is_refused(hub, body, message):
    hub.body = body
    with pytest.raises(HubError, match=message):
        resolve("org/model")


def test_unreachable_hub_is_named_in_error(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:1")
    with pytest.raises(HubError, match="cannot reach the Hub at http://127.0.0.1:1 for org/model"):
        resolve("org/model", timeout=2)


@pytest.mark.parametrize(
    "repo_id",
    [
        "model",
        "org/",
        "/model",
        "org/model/extra",
        "org/my model",
        "",
        3,
        "owner/..",
        "../model",
        "owner/.model",
        "owner/model.",
        "owner/-model",
        "owner/model-",
        "owner/my--model",
        "owner/my..model",
        "owner/model\n",
        "owner/" + "m" * 97,
    ],
)
def test_model_id_must_be_owner_and_name(hub, repo_id):
    with pytest.raises(HubError, match="named as owner/name"):
        resolve(repo_id)
    assert hub.requests == []


@pytest.mark.parametrize("revision", ["", "my branch", None])
def test_revision_must_be_branch_tag_or_commit(hub, revision):
    with pytest.raises(HubError, match="a revision is a branch, a tag, or a commit"):
        resolve("org/model", revision)


def test_default_hub_is_hugging_face(monkeypatch):
    import httpx

    from ai_functions.experimental.jit.decision import hub as hub_module

    seen = []

    def fake_get(url, **kwargs):
        seen.append(url)
        return httpx.Response(200, json={"sha": COMMIT, "siblings": [{"rfilename": name} for name in HMF_FILES]})

    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(hub_module.httpx, "get", fake_get)
    assert resolve("org/model").kind == HMF
    assert seen == ["https://huggingface.co/api/models/org/model/revision/main"]


@pytest.mark.parametrize(
    "repo_id", ["StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "a/b", "org_1/model.v2", "o/" + "m" * 96]
)
def test_valid_model_ids_are_accepted(hub, repo_id):
    hub.files(HMF_FILES)
    assert resolve(repo_id).repo_id == repo_id


def test_token_comes_from_environment_before_login_file(tmp_path, monkeypatch):
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("hf_from_file\n")
    assert hub_token() == "hf_from_file"
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    assert hub_token() == "hf_from_env"


def test_token_file_can_be_elsewhere(tmp_path, monkeypatch):
    (tmp_path / "elsewhere").write_text("hf_elsewhere")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "elsewhere"))
    assert hub_token() == "hf_elsewhere"


def test_default_login_file_is_under_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "cache" / "huggingface").mkdir(parents=True)
    (tmp_path / "cache" / "huggingface" / "token").write_text("hf_cached")
    assert hub_token() == "hf_cached"


def test_without_token_anywhere_there_is_none(tmp_path):
    assert hub_token() is None
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("  \n")
    assert hub_token() is None


def test_logged_in_token_is_sent_to_hub(hub, tmp_path):
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("hf_logged_in")
    resolve("org/model")
    assert hub.requests[0][1] == "Bearer hf_logged_in"


def test_gated_model_without_token_is_refused(hub):
    hub.files(V2_FILES, gated="manual")
    with pytest.raises(
        HubError, match="org/model is gated, so accept its terms on the Hub, then set HF_TOKEN or log in"
    ):
        resolve("org/model")
    assert hub.downloads == []


@pytest.mark.parametrize(
    ("files", "probe"),
    [
        (V2_FILES, "decision_config.json"),
        (V1_FILES, "strands_decider_config.json"),
        (HMF_FILES, "decision_prompt.json"),
    ],
)
@pytest.mark.parametrize("status", [200, 302])
def test_gated_model_that_token_may_download_is_accepted(hub, monkeypatch, files, probe, status):
    monkeypatch.setenv("HF_TOKEN", "hf_ok")
    hub.files(files, gated="auto")
    hub.download_status = status
    assert resolve("org/model").commit == COMMIT
    assert hub.downloads[0] == (f"/org/model/resolve/{COMMIT}/{probe}", "Bearer hf_ok")


@pytest.mark.parametrize("status", [401, 403])
def test_gated_model_that_token_may_not_download_is_refused(hub, monkeypatch, status):
    monkeypatch.setenv("HF_TOKEN", "hf_no")
    hub.files(V2_FILES, gated="manual")
    hub.download_status = status
    with pytest.raises(HubError, match=f"is gated, and the token may not download it \\({status}\\)"):
        resolve("org/model")


def test_gated_model_whose_access_cannot_be_checked_is_refused(hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    hub.files(V2_FILES, gated="manual")
    hub.download_status = 500
    with pytest.raises(HubError, match="cannot check access to the gated org/model \\(status 500\\)"):
        resolve("org/model")


def test_open_model_is_not_checked_for_access(hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    hub.files(V2_FILES, gated=False)
    resolve("org/model")
    assert hub.downloads == []


def test_older_token_variable_is_read_after_new_one(tmp_path, monkeypatch):
    (tmp_path / "hf_home").mkdir()
    (tmp_path / "hf_home" / "token").write_text("hf_from_file")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_older")
    assert hub_token() == "hf_older"
    monkeypatch.setenv("HF_TOKEN", "hf_newer")
    assert hub_token() == "hf_newer"


def test_refusal_names_every_file_v1_checkpoint_may_have(hub):
    hub.files(["config.json"])
    with pytest.raises(HubError) as refused:
        resolve("org/model")
    for name in ("strands_decider_config.json", "hobson_config.json", "head.safetensors", "slot_head.pt"):
        assert name in str(refused.value)


def test_v1_checkpoint_base_model_is_pinned_from_its_settings(hub):
    hub.files(V1_FILES)
    hub.v1_config = {"base_model": "Qwen/base-model", "base_revision": "v2.0"}
    model = resolve("org/model")
    assert model.base == f"Qwen/base-model@{BASE_COMMIT}"
    assert hub.file_reads == [f"/org/model/resolve/{COMMIT}/strands_decider_config.json"]
    assert hub.requests[-1][0] == "/api/models/Qwen/base-model/revision/v2.0"


def test_v1_checkpoint_base_revision_comes_from_its_provenance(hub):
    hub.files(["hobson_config.json", "head.safetensors", "provenance.json"])
    hub.provenance = {"base_model": "Qwen/base-model", "base_model_revision": "abc123"}
    assert resolve("org/model").base == f"Qwen/base-model@{BASE_COMMIT}"
    assert hub.requests[-1][0] == "/api/models/Qwen/base-model/revision/abc123"


def test_provenance_of_another_base_model_is_not_used(hub):
    hub.files(["hobson_config.json", "head.safetensors", "provenance.json"])
    hub.provenance = {"base_model": "Qwen/other", "base_model_revision": "abc123"}
    resolve("org/model")
    assert hub.requests[-1][0] == "/api/models/Qwen/base-model/revision/main"


def test_other_kinds_name_no_base_model(hub):
    for files in (V2_FILES, HMF_FILES):
        hub.files(files)
        assert resolve("org/model").base is None
    assert hub.file_reads == []


def test_gated_v1_base_without_token_is_refused_when_job_is_written(hub):
    hub.files(V1_FILES)
    hub.base_info = {**hub.base_info, "gated": "manual"}
    with pytest.raises(HubError, match="the base model Qwen/base-model that org/model was trained on is gated"):
        resolve("org/model")


@pytest.mark.parametrize(("status", "accepted"), [(302, True), (403, False)])
def test_gated_v1_base_is_checked_with_token(hub, monkeypatch, status, accepted):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    hub.files(V1_FILES)
    hub.base_info = {**hub.base_info, "gated": "auto"}
    hub.base_download_status = status
    if accepted:
        assert resolve("org/model").base == f"Qwen/base-model@{BASE_COMMIT}"
    else:
        with pytest.raises(HubError, match="that org/model was trained on is gated, and the token may not download it"):
            resolve("org/model")
    assert hub.downloads[-1] == (f"/Qwen/base-model/resolve/{BASE_COMMIT}/config.json", "Bearer hf_x")


@pytest.mark.parametrize(
    ("status", "message"),
    [(404, "has no model the base model Qwen/base-model that org/model was trained on"), (401, "refused access to")],
)
def test_v1_base_that_cannot_be_found_is_refused(hub, status, message):
    hub.files(V1_FILES)
    hub.base_status = status
    with pytest.raises(HubError, match=message):
        resolve("org/model")


@pytest.mark.parametrize("config", [{}, {"base_model": "/local/path"}, {"base_model": 3}, ["a"]])
def test_v1_checkpoint_that_names_no_base_on_hub_is_refused(hub, config):
    hub.files(V1_FILES)
    hub.v1_config = config
    with pytest.raises(HubError, match="names no base model on the Hub"):
        resolve("org/model")


def test_v1_checkpoint_whose_settings_cannot_be_read_is_refused(hub):
    hub.files(V1_FILES)
    hub.v1_config = None
    with pytest.raises(HubError, match="cannot read strands_decider_config.json of org/model \\(status 404\\)"):
        resolve("org/model")
