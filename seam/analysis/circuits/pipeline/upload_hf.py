"""upload_hf.py DIR REPO PATH: make PATH in the Hugging Face dataset REPO (created private if missing) hold exactly
the files under DIR (following one symlink level), in one commit: files under PATH that DIR does not have are deleted,
so a rerun of a job never leaves an earlier run's outputs next to its own. Auth: the box's HF login ($HF_HOME/token)
or $HF_TOKEN. run_task.sh calls it only when HF_REPO is set."""
import os, sys
from huggingface_hub import HfApi

d, repo, path = os.path.realpath(sys.argv[1]), sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path=d, path_in_repo=path, repo_id=repo, repo_type="dataset",
                  delete_patterns="*", commit_message=f"{path}: circuit search outputs")
print("uploaded", d, "->", repo, path)
