"""HF1.ASYNC 10.1 Bounded Async DAG Scheduler Hardening & Negative-Control Tests."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import task_scheduler


class HF1AsyncSchedulerTests(unittest.TestCase):
    def test_cycle_and_unknown_dep_rejected_before_execution(self):
        t1 = task_scheduler.TaskSpec(id='a', cmd=[sys.executable, '-c', 'pass'], deps=['b'])
        t2 = task_scheduler.TaskSpec(id='b', cmd=[sys.executable, '-c', 'pass'], deps=['a'])
        with self.assertRaises(ValueError):
            task_scheduler.validate_dag([t1, t2])

        t3 = task_scheduler.TaskSpec(id='x', cmd=[sys.executable, '-c', 'pass'], deps=['nonexistent'])
        with self.assertRaises(ValueError):
            task_scheduler.validate_dag([t3])

    def test_typed_validator_stale_output_timeout_and_resource_block(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stale_file = root / 'stale.txt'
            stale_file.write_text('old-bytes', encoding='utf8')
            # Backdate mtime by 2 seconds so freshness check can reliably detect untouched file
            old_t = time.time() - 5.0
            import os
            os.utime(stale_file, (old_t, old_t))

            good_file = root / 'good.json'
            bad_val_file = root / 'bad_val.json'

            sched = task_scheduler.BoundedDAGScheduler(root, max_blender=1, max_cpu_python=2)
            tasks = [
                # 1. Valid producer with typed validator -> PASS
                task_scheduler.TaskSpec(
                    id='valid_ok',
                    cmd=[sys.executable, '-c', f"import pathlib,json; pathlib.Path(r'{good_file}').write_text(json.dumps({{'ok': True}}))"],
                    expected_outputs=[str(good_file)],
                    require_fresh_outputs=True,
                    output_validator=lambda: (json.loads(good_file.read_text())['ok'] is True, 'ok_flag'),
                ),
                # 2. Stale output with rc=0 -> MUST FAIL!
                task_scheduler.TaskSpec(
                    id='stale_rc0',
                    cmd=[sys.executable, '-c', 'pass'],
                    expected_outputs=[str(stale_file)],
                    require_fresh_outputs=True,
                ),
                # 3. Typed output validator rejects rc=0 invalid payload -> FAIL + downstream skipped!
                task_scheduler.TaskSpec(
                    id='bad_validator',
                    cmd=[sys.executable, '-c', f"import pathlib; pathlib.Path(r'{bad_val_file}').write_text('{{}}')"],
                    expected_outputs=[str(bad_val_file)],
                    output_validator=lambda: (False, 'missing_required_schema_field'),
                ),
                task_scheduler.TaskSpec(
                    id='downstream_of_bad',
                    cmd=[sys.executable, '-c', 'pass'],
                    deps=['bad_validator'],
                ),
                # 4. Timeout kills hung subprocess cleanly -> FAIL rc=-9
                task_scheduler.TaskSpec(
                    id='timeout_kill',
                    cmd=[sys.executable, '-c', 'import time; time.sleep(20)'],
                    timeout_s=0.8,
                ),
                # 5. Impossible disk demand -> BLOCKED_RESOURCE
                task_scheduler.TaskSpec(
                    id='disk_blocked',
                    cmd=[sys.executable, '-c', 'pass'],
                    estimated_disk_gib=999999.0,
                ),
            ]
            ledger = asyncio.run(sched.run_dag(tasks))
            by_id = {x['id']: x for x in ledger['tasks']}
            self.assertEqual(by_id['valid_ok']['status'], 'PASS')
            self.assertEqual(by_id['stale_rc0']['status'], 'FAIL')
            self.assertIn('stale_unchanged_output', by_id['stale_rc0']['error_tail'])
            self.assertEqual(by_id['bad_validator']['status'], 'FAIL')
            self.assertEqual(by_id['downstream_of_bad']['status'], 'SKIPPED_DEP_FAILED')
            self.assertEqual(by_id['timeout_kill']['status'], 'FAIL')
            self.assertEqual(by_id['timeout_kill']['returncode'], -9)
            self.assertEqual(by_id['disk_blocked']['status'], 'BLOCKED_RESOURCE')
            self.assertTrue((root / 'TASK_EXECUTION_LEDGER.json').is_file())
            self.assertTrue((root / 'RESOURCE_TELEMETRY.jsonl').is_file())

    def test_cancellation_terminates_running_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sched = task_scheduler.BoundedDAGScheduler(root, max_cpu_python=1)
            t_long = task_scheduler.TaskSpec(
                id='long_sleep',
                cmd=[sys.executable, '-c', 'import time; time.sleep(30)'],
                timeout_s=60.0,
            )

            async def _run_and_cancel():
                fut = asyncio.create_task(sched.run_dag([t_long]))
                await asyncio.sleep(0.4)
                fut.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await fut

            t0 = time.time()
            asyncio.run(_run_and_cancel())
            self.assertLess(time.time() - t0, 8.0)


if __name__ == '__main__':
    unittest.main()
