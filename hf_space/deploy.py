"""
Assemble and upload the Hugging Face Space.

    python hf_space/deploy.py                 # uses the account of `hf auth login`, Space name surfaceguard-ai

The weights (models/convnext_unet.pth), the rules (models/v19_best_params.json) and the measured holdout scores are
copied from the repository into hf_space/models/ first; example strips must already be in hf_space/examples/.
"""
import os
import shutil
import sys

from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SPACE_NAME = sys.argv[1] if len(sys.argv) > 1 else "surfaceguard-ai"

os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
for f in ("convnext_unet.pth", "v19_best_params.json"):
    shutil.copy2(os.path.join(REPO, "models", f), os.path.join(HERE, "models", f))
if not os.path.exists(os.path.join(HERE, "models", "app_evaluation.json")):
    print("note: models/app_evaluation.json missing - the model card shows no holdout table until it is uploaded")

api = HfApi()
user = api.whoami()["name"]
repo_id = f"{user}/{SPACE_NAME}"
api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=HERE, repo_id=repo_id, repo_type="space",
                  allow_patterns=["app.py", "inference.py", "requirements.txt", "README.md", "models/*", "examples/*"],
                  commit_message="SurfaceGuard AI: ConvNeXt-Tiny U-Net with the v19 competition pipeline")
print(f"uploaded -> https://huggingface.co/spaces/{repo_id}")
print(f"app URL  -> https://{user.lower()}-{SPACE_NAME}.hf.space")
