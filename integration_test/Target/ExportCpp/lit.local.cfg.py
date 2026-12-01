import platform
import shutil

if platform.system() == "Linux" and shutil.which("clang++"):
    config.available_features.add("clang-asan")
