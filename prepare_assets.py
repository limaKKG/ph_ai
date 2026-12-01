import importlib.util
from pathlib import Path
import subprocess

COMMIT = "1b86ece576591213e2b666ebf59508454200ca97"


def main():
    package = importlib.util.find_spec("mujoco_playground")
    target = Path(package.origin).parent / "external_deps" / "mujoco_menagerie"
    if (target / "franka_emika_panda" / "panda.xml").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    commands = []
    if not (target / ".git").exists():
        commands.extend([
            ["git", "init", str(target)],
            ["git", "-C", str(target), "remote", "add", "origin", "https://github.com/google-deepmind/mujoco_menagerie.git"],
        ])
    commands.extend([
        ["git", "-C", str(target), "sparse-checkout", "set", "franka_emika_panda"],
        ["git", "-C", str(target), "fetch", "--depth", "1", "--filter=blob:none", "origin", COMMIT],
        ["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"],
    ])
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
