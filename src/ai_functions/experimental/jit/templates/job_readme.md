# Training $point $version by hand

This folder is the compile of $version of the decision point $point, which the runner of the JIT
folder `$folder` wrote. Its backend is manual, so a person trains it and serves it.

1. Copy this folder to the machine that trains, at `$location`:

   ```sh
   rsync -a $job/ <machine>:$location/
   ```

2. On that machine, run the job from HMF's `training/` folder:

   ```sh
   cd <hmf>/training && bash $location/commands.sh > $location/commands.log 2>&1
   ```

3. Copy the reports back into this folder, so that the runner judges the version at its next tick:

   ```sh
   mkdir -p $job/adapter
   rsync -a <machine>:$location/reports/ $job/reports/
   rsync -a <machine>:$location/adapter/$calibration $job/adapter/
   ```

   Copy the whole `adapter/` folder back too if the version should be served from this machine.

4. Once the runner says $version is accepted, start a server of it, from HMF's `training/` folder on
   the machine that serves:

   ```sh
   $serve
   ```

   The server listens on 127.0.0.1 only. From another machine, reach it through SSH, for example
   with `ssh -N -L $port:127.0.0.1:$port <machine>`. Keep the tunnel open while runs use the
   version; if it closes, runs fall back to the LLM until it's back.

5. Make it live, so that the runs that start from then on use it:

   ```sh
   python -m ai_functions.experimental.jit serve $folder $point $version --url http://127.0.0.1:$port
   ```
