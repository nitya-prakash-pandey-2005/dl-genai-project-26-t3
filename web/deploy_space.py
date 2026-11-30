"""
Upload the built web app (web/dist) as a static Hugging Face Space.

    cd web && npx vite build && cd .. && python web/deploy_space.py [space-name]

Needs `hf auth login` with a write token. dist/ must contain model/surfaceguard_convnext_unet.onnx and examples/
(both copied into public/ by the data scripts; they are not in git).
"""
import os
import shutil
import sys
import tempfile

from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.abspath(__file__))
SPACE = sys.argv[1] if len(sys.argv) > 1 else "surfaceguard-ai"
dist = os.path.join(HERE, "dist")
for need in ("index.html", os.path.join("model", "surfaceguard_convnext_unet.onnx"), "examples", "assets"):
    assert os.path.exists(os.path.join(dist, need)), f"missing dist/{need} - build first"

stage = tempfile.mkdtemp(prefix="sg_space_")
shutil.copytree(dist, stage, dirs_exist_ok=True)
shutil.copy2(os.path.join(HERE, "space", "README.md"), os.path.join(stage, "README.md"))

api = HfApi()
user = api.whoami()["name"]
repo_id = f"{user}/{SPACE}"
api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path=stage, repo_id=repo_id, repo_type="space", delete_patterns=["*"],
                  commit_message="SurfaceGuard AI: in-browser ConvNeXt-Tiny U-Net (ONNX Runtime Web)")
shutil.rmtree(stage, ignore_errors=True)
print(f"Space page : https://huggingface.co/spaces/{repo_id}")
print(f"Direct app : https://{user.lower()}-{SPACE}.static.hf.space")
