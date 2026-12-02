import os
import csv
import time
from tqdm import tqdm
import torch
from torchvision.utils import save_image
from lpipsPyTorch.modules.lpips import LPIPS
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.image_utils import psnr
from utils.loss_utils import ssim


def run_evaluation(dataset, pipe, iteration, output_path):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    test_cameras = scene.getTestCameras()
    lpips_fn = LPIPS("vgg").to("cuda").eval()
    ssims_list, psnrs_list, lpipss_list = [], [], []
    render_time = 0.0

    os.makedirs(os.path.join(output_path, "gt"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "pred"), exist_ok=True)

    # Warm up before timing CUDA renders.
    for _ in range(3):
        render(test_cameras[0], gaussians, pipe, background)
    torch.cuda.synchronize()

    for i, cam in enumerate(tqdm(test_cameras, desc=f"Evaluating iteration {scene.loaded_iter}")):
        start = time.perf_counter()
        img = render(cam, gaussians, pipe, background)["render"]
        torch.cuda.synchronize()
        render_time += time.perf_counter() - start

        rendered = torch.clamp(img[:3], 0.0, 1.0).unsqueeze(0)
        gt = torch.clamp(cam.original_image.cuda()[:3], 0.0, 1.0).unsqueeze(0)

        psnrs_list.append(psnr(rendered, gt).mean())
        ssims_list.append(ssim(rendered, gt))
        lpipss_list.append(lpips_fn(rendered, gt).mean())

        filename = f"{i:05d}.png"
        save_image(gt[0], os.path.join(output_path, "gt", filename))
        save_image(rendered[0], os.path.join(output_path, "pred", filename))

    results = {
        "PSNR": torch.tensor(psnrs_list).mean().item(),
        "SSIM": torch.tensor(ssims_list).mean().item(),
        "LPIPS": torch.tensor(lpipss_list).mean().item(),
        "FPS": len(test_cameras) / render_time,
        "Points": gaussians.get_xyz.shape[0],
    }
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluation script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--output", default="results", type=str)
    parser.add_argument("--training_time", default=-1, type=float)
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    dataset, iteration, pipe = model.extract(args), args.iteration, pipeline.extract(args)

    with torch.no_grad():
        output_root = os.path.join(args.model_path, "results")
        os.makedirs(output_root, exist_ok=True)
        results = run_evaluation(dataset, pipe, iteration, output_root)
        results["training_time"] = args.training_time

        results_tsv_path = os.path.join(output_root, f"{args.output}.tsv")
        with open(results_tsv_path, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=["PSNR", "SSIM", "LPIPS", "FPS", "training_time", "Points"], delimiter="\t")
            writer.writeheader()
            writer.writerow(results)

        print("---")
        print(f"PSNR:             {results['PSNR']:.5f}")
        print(f"SSIM:             {results['SSIM']:.6f}")
        print(f"LPIPS:            {results['LPIPS']:.6f}")
        print(f"FPS:              {results['FPS']:.3f}")
        print(f"Training time:    {results['training_time']}")
        print(f"Points:           {results['Points']}")
        print(f"Results saved to {results_tsv_path}")
