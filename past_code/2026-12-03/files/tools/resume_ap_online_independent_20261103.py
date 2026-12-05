"""Resume the frozen online study independently of the failed 30B smoke gate.

Only scheduling changes: retain policies, seeds, audits and completed records.
Exclude contended GPU 4; retry model startup at most four times.
"""
import hashlib
import os
from pathlib import Path
import time

import recover_ap_resources_20261103 as recovery


def main():
    online = recovery.online
    run = online.run
    run.idle_gpus = recovery.idle
    run.atomic(online.OUT / 'independent_resume.json', dict(
        pid=os.getpid(), reason='30B OS protocol failure must not block online study',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy_changes=False, excluded_gpu_indices=[4], max_startup_attempts=4))
    for attempt in range(1, 5):
        try:
            online.main()
            return
        except Exception as exc:
            startup = any(s in str(exc) for s in (
                'Owned service exited:', 'Model startup timeout'))
            if not startup or attempt == 4:
                raise
            run.atomic(online.OUT / 'independent_retry.json', dict(
                attempt=attempt, error=str(exc), pid=os.getpid()))
            time.sleep(60)


if __name__ == '__main__':
    main()
