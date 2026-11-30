"""Installs a Slicer extension (and the extensions it depends on) from the Extensions Server, for the self-test
workflow.

Usage: Slicer --no-splash --no-main-window --python-script install_extension.py <ExtensionName>
"""
import sys
import slicer

name = sys.argv[-1]
em = slicer.app.extensionsManagerModel()
em.interactive = False
em.updateExtensionsMetadataFromServer(True, True)
ok = em.isExtensionInstalled(name) or em.downloadAndInstallExtensionByName(name, True, True)
print(f"Install {name}: {'OK' if ok else 'FAILED'}", flush=True)
slicer.util.exit(0 if ok else 1)
