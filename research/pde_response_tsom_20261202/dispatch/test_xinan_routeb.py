"""Exercise the Route B launch guard and archive contract without using the RTX."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import routeb_gpu_remote as worker
import xinan_routeb as queue


class QueueTests(unittest.TestCase):
    def test_prior_work_blocks_even_when_gpu_would_be_idle(self):
        waiting = {"ready": False, "route_a_pending": ["pcie_6_128"]}
        with patch.object(queue, "incumbent_status", return_value=waiting), patch.object(queue, "device_status") as device:
            self.assertEqual(queue.ready_device("prelaunch"), {"ready": False, "incumbent": waiting})
        device.assert_not_called()

    def test_windows_probe_protects_python_when_nvidia_reports_zero(self):
        processes = json.dumps([{"ProcessId": 10868, "CommandLine": "python.exe -m dispatch.train_remote"}])
        gpu = "NVIDIA GeForce RTX 4060 Laptop GPU, 0, 12, 8188\n"
        with patch.object(worker, "query", side_effect=[processes, "", gpu]):
            status = worker.probe()
        self.assertFalse(status["ready"])
        self.assertEqual(status["protected"], [10868])

        with patch.object(worker, "query", side_effect=["[]", "10868, [Not Found]\n"]):
            with self.assertRaises(RuntimeError):
                worker.probe()

    def test_missing_incumbent_lease_is_never_created(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            absent = Path(tmp) / "missing"
            with patch.object(queue, "LEASES", (absent,)), self.assertRaises(FileNotFoundError):
                queue.exclusive_leases(stack)
            self.assertFalse(absent.exists())

    def test_prelaunch_checks_again_after_staging(self):
        idle = {"ready": True}
        busy = {"ready": False}
        states = [idle, idle, idle, busy, idle, idle, idle, idle]
        observed = []

        def check(phase):
            observed.append(phase)
            return states.pop(0)

        def launch(*args, **kwargs):
            self.assertEqual(observed.count("prelaunch"), 2)
            return subprocess.CompletedProcess(args, 0)

        with (patch.object(queue, "ready_device", side_effect=check), patch.object(queue, "exclusive_leases"),
              patch.object(queue, "stage") as stage, patch.object(queue, "remote_python", side_effect=launch) as runner,
              patch.object(queue, "sleep"), patch.object(queue, "note"), patch("builtins.print")):
            queue.run_queued({"revision": "r01"}, {"label": "pilot"}, Path("capsule.zip"))
        stage.assert_called_once()
        runner.assert_called_once()

    def test_narrowed_layer2_requires_exact_job_scope_and_packaged_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            task = root / "routeb"
            part2 = root / "part2"
            dispatch = task / "dispatch"
            dispatch.mkdir(parents=True)
            observation = part2 / "dataset_multiband/online/test_obs.npz"
            warm = part2 / "results/inverse_r07/shared_1lambda/prefix/test_obs.npz"
            for path, fields in ((observation, ["metadata.npy", "f1_Y.npy", "f1_mask.npy", "f1_tx_index.npy", "f1_rx_index.npy"]),
                                 (warm, queue.WARM_ARRAYS)):
                path.parent.mkdir(parents=True, exist_ok=True)
                with ZipFile(path, "w") as arrays:
                    for name in fields:
                        arrays.writestr(name, "fixture")
            warm.with_suffix(".json").write_text('{"observation":"test_obs","selected_index":0}', encoding="utf-8")
            script = task / "runner.py"
            script.write_text("pass\n", encoding="utf-8")
            files = [dict(source=path.relative_to(root).as_posix(), destination=dest, kind=kind)
                     for path, dest, kind in [(script, "runner.py", "code"), (observation, "online/obs.npz", "online_observation"),
                                              (warm, "warm/obs.npz", "warm_prefix"), (warm.with_suffix(".json"), "warm/obs.json", "warm_prefix")]]
            job = dict(label="pilot", argv=["runner.py", "--out", "{output}", "--case", "test_obs"], expected_outputs=["RUN.json"])
            plan = dispatch / "plan.freeze.json"
            plan.write_text(json.dumps(dict(schema=queue.SCHEMA, revision="r01", layer2_receipt="layer2.json",
                                            files=files, jobs=[job])), encoding="utf-8")
            decision = task / "layer2.json"
            with patch.multiple(queue, HERE=task, ARTIFACTS=root, PART2=part2, DISPATCH=dispatch, PLAN=plan):
                with self.assertRaises(FileNotFoundError):
                    queue.frozen_contract()
                permitted = dict(revision="r01", decision="narrowed", permitted_jobs=["main"], gpu_observations=["test_obs"])
                decision.write_text(json.dumps(permitted), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "narrowed"):
                    queue.frozen_contract()
                permitted.update(permitted_jobs=["pilot"], gpu_observations=["different_obs"])
                decision.write_text(json.dumps(permitted), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "narrowed"):
                    queue.frozen_contract()
                permitted["gpu_observations"] = ["test_obs"]
                decision.write_text(json.dumps(permitted), encoding="utf-8")
                spec, sources = queue.frozen_contract()
                capsule = queue.save_capsule(spec, sources)
                self.assertEqual(capsule, queue.save_capsule(spec, sources))
                with ZipFile(capsule) as frozen:
                    self.assertEqual(set(frozen.namelist()), set(sources) | {"RUN_SPEC.json"})
                with ZipFile(observation, "a") as arrays:
                    arrays.writestr("material_fine.npy", "fixture")
                with self.assertRaisesRegex(ValueError, "Non-fit array"):
                    queue.frozen_contract()

    def test_atomic_result_is_reused_and_can_be_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            revision = Path(tmp) / "r01"
            work = revision / "input"
            work.mkdir(parents=True)
            job = dict(label="pilot", argv=["runner.py", "{output}"], expected_outputs=["RUN.json"])
            worker.atomic_json(work / "RUN_SPEC.json", dict(schema=queue.SCHEMA, revision="r01", jobs=[job]))
            script = work / "runner.py"
            script.write_text("import sys\nfrom pathlib import Path\n(Path(sys.argv[1])/'RUN.json').write_text('{}')\n", encoding="utf-8")
            lock = SimpleNamespace(locking=lambda *args: None, LK_NBLCK=1)
            with patch.dict(sys.modules, msvcrt=lock), patch.object(worker, "probe", return_value={"ready": False}):
                self.assertEqual(worker.run(revision, "pilot"), 75)
            output = revision / "runs/pilot"
            self.assertFalse((output / "RUN.json").exists())
            with patch.dict(sys.modules, msvcrt=lock), patch.object(worker, "probe", return_value={"ready": True}):
                self.assertEqual(worker.run(revision, "pilot"), 0)
            script.write_text("raise RuntimeError('should never re-run')\n", encoding="utf-8")
            with patch.dict(sys.modules, msvcrt=lock), patch.object(worker, "probe") as probe:
                self.assertEqual(worker.run(revision, "pilot"), 0)
                probe.assert_not_called()
            queue.validate_return(output, "r01", job)
            worker.archive(revision, "pilot")
            with ZipFile(revision / "pilot.zip") as returned:
                self.assertEqual(set(returned.namelist()), {"RUN.json", "EXECUTION_COMPLETE.json"})


if __name__ == "__main__":
    unittest.main()
