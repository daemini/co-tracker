import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from cotracker.predictor import CoTrackerPredictor
from cotracker.utils.visualizer import read_video_from_path
import trajectory_utils


def process_video(model, device, video_path, out_case3, out_case6,
                  video_length=32, step_size=16,
                  filter_percent=3.0, window_size=5, rdp_epsilon=0.05,
                  line_width=2.0, grid_size=30):
    vid_np = read_video_from_path(video_path)
    if vid_np is None:
        print(f"  Failed to read {video_path}")
        return 0

    video_tensor = torch.from_numpy(vid_np).permute(0, 3, 1, 2)[None].float().to(device)
    total_frames = int(video_tensor.shape[1])
    saved = 0

    for start_frame in range(0, total_frames, step_size):
        end_frame = min(start_frame + video_length, total_frames)
        if end_frame - start_frame < 5:
            continue
        video_chunk = video_tensor[:, start_frame:end_frame]

        with torch.no_grad():
            pred_tracks, pred_visibility = model(video_chunk, grid_size=grid_size)

        raw_tracks = pred_tracks[0].cpu().numpy()
        raw_visibility = pred_visibility[0].cpu().numpy()
        bg_img = video_chunk[0, 0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)

        def _process_and_save(base_dir, ep_name, start_frame, end_frame, tracks, vis, filter_p, smooth, rdp_eps, case_label):
            cur_tracks = tracks.copy()
            cur_vis = vis.copy()
            if filter_p:
                cur_tracks, cur_vis, _ = trajectory_utils.filter_tracks_by_length(cur_tracks, cur_vis, top_p_percent=filter_p)
            if smooth:
                cur_tracks = trajectory_utils.smooth_tracks_moving_average(cur_tracks, window_size=window_size)
            if rdp_eps:
                final_tracks = trajectory_utils.simplify_tracks_rdp(cur_tracks, epsilon=rdp_eps)
            else:
                final_tracks = cur_tracks

            out_dir = os.path.join(base_dir, ep_name)
            os.makedirs(out_dir, exist_ok=True)
            dpi = 100
            h, w = bg_img.shape[:2]
            fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
            ax = plt.axes([0, 0, 1, 1])
            ax.set_axis_off()
            trajectory_utils.visualize_tracks_gradient(bg_img, final_tracks, ax=ax, linewidth=line_width)
            save_name = f"{ep_name}_frame_{start_frame}_{end_frame}.png"
            plt.savefig(os.path.join(out_dir, save_name), dpi=dpi)
            plt.close(fig)

        ep_name = os.path.splitext(os.path.basename(video_path))[0]
        _process_and_save(out_case3, ep_name, start_frame, end_frame, raw_tracks, raw_visibility, filter_percent, True, None, 'case3')
        _process_and_save(out_case6, ep_name, start_frame, end_frame, raw_tracks, raw_visibility, filter_percent, True, rdp_epsilon, 'case6')
        saved += 2

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', default='/data/dmini/datasets', help='Root dataset path')
    parser.add_argument('--tasks', nargs='*', default=None, help='Specific tasks to process')
    parser.add_argument('--video_rel', default='videos/chunk-000/observation.images.image', help='Relative path to videos under each task')
    parser.add_argument('--checkpoint', default='./checkpoints/scaled_offline.pth', help='Model checkpoint')
    parser.add_argument('--device', default=None, help='Torch device (cuda:0 or cpu)')
    parser.add_argument('--video_length', type=int, default=32)
    parser.add_argument('--step_size', type=int, default=16)
    parser.add_argument('--grid_size', type=int, default=30)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    print(f"Loading model from {args.checkpoint} on device {device}")
    model = CoTrackerPredictor(checkpoint=args.checkpoint)
    if device.type == 'cuda':
        model = model.cuda()

    dataset_path = args.dataset_path
    if args.tasks:
        dataset_list = args.tasks
    else:
        dataset_list = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d)) and d not in ['.cache', 'huggingface']])

    total_saved = 0
    for task in dataset_list:
        libero_chunk = os.path.join(dataset_path, task, args.video_rel)
        if not os.path.isdir(libero_chunk):
            print(f"Skipping {task}: {libero_chunk} not found")
            continue
        print(f"Processing task: {task} -> {libero_chunk}")

        base_case3 = os.path.join(dataset_path, task, 'case3')
        base_case6 = os.path.join(dataset_path, task, 'case6')
        os.makedirs(base_case3, exist_ok=True)
        os.makedirs(base_case6, exist_ok=True)

        video_files = sorted([f for f in os.listdir(libero_chunk) if f.lower().endswith('.mp4')])
        if not video_files:
            print(f"  No mp4 files in {libero_chunk}, skipping")
            continue

        for vf in video_files:
            video_path = os.path.join(libero_chunk, vf)
            print(f"  > Loading {vf}")
            try:
                saved = process_video(model, device, video_path, base_case3, base_case6,
                                      video_length=args.video_length, step_size=args.step_size,
                                      filter_percent=3.0, window_size=5, rdp_epsilon=0.05,
                                      line_width=2.0, grid_size=args.grid_size)
                total_saved += saved
            except Exception as e:
                print(f"  Error processing {video_path}: {e}")

        print(f"Finished task {task}")

    print(f"Done. Total images saved: {total_saved}")


if __name__ == '__main__':
    main()
