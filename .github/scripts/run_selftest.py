"""Runs the self-test of a scripted module and exits Slicer with 0 if it passed, 1 otherwise.

Usage: Slicer --no-splash --additional-module-paths <module dir> --python-script run_selftest.py <ModuleName>

With the environment variable FAIL_ON_SKIPPED_TESTS=1, the run also fails if the self-test reports skipped tests
(the module tests report them with a "Skipped tests: ..." message), for runs where all the optional dependencies
were installed so every test is expected to run.
"""
import os
import sys
import traceback
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleTest

moduleName = sys.argv[-1]
failOnSkipped = os.environ.get("FAIL_ON_SKIPPED_TESTS") == "1"
skippedMessages = []

# Print each test step: delayDisplay messages are not shown in headless runs otherwise
_delayDisplay = ScriptedLoadableModuleTest.delayDisplay
def _printingDelayDisplay(self, message, *args, **kwargs):
  print(f"  {message}", flush=True)
  if str(message).startswith("Skipped tests:"):
    skippedMessages.append(message)
  return _delayDisplay(self, message, *args, **kwargs)
ScriptedLoadableModuleTest.delayDisplay = _printingDelayDisplay

exitCode = 1
if moduleName not in slicer.selfTests:
  print(f"ERROR: no self-test found for module '{moduleName}'. Did the module load?", flush=True)
else:
  try:
    print(f"Running {moduleName} self-test", flush=True)
    slicer.selfTests[moduleName]()
    if failOnSkipped and skippedMessages:
      print(f"RESULT: {moduleName} self-test FAILED: tests were skipped although their dependencies were installed "
            f"({'; '.join(skippedMessages)})", flush=True)
    else:
      print(f"RESULT: {moduleName} self-test PASSED", flush=True)
      exitCode = 0
  except Exception:
    traceback.print_exc()
    print(f"RESULT: {moduleName} self-test FAILED", flush=True)
slicer.util.exit(exitCode)
