import time

from huggingface_hub import HfApi

api = HfApi()
repo_id = "ghanaopenai/ghana-mt-corpus-tiny"
folder = "/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf/ghana-tiny-large-separated"
collection_slug = "ghanaopenai/ghana-mt-corpus-6b09915aa0802b81deb5f16c"

started = time.time()
api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
print("REPO_CREATED", repo_id, flush=True)
existing = api.list_repo_files(repo_id, repo_type="dataset")
if existing:
    api.delete_files(repo_id=repo_id, repo_type="dataset", delete_patterns=existing, commit_message="Replace tiny dataset with response-coverage subset from large")
    print("REPO_CLEARED", len(existing), flush=True)
api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=folder, commit_message="Upload Ghana MT Tiny response-coverage subset from large")
print("UPLOAD_DONE", repo_id, flush=True)
api.add_collection_item(collection_slug=collection_slug, item_id=repo_id, item_type="dataset", exists_ok=True)
print("COLLECTION_ITEM_ADDED", repo_id, flush=True)
info = api.repo_info(repo_id, repo_type="dataset")
print("VERIFIED_FILES", len(info.siblings or []), flush=True)
print("PUSH_DONE", "ELAPSED_S", round(time.time() - started), flush=True)
