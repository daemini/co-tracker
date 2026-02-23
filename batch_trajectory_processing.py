import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from cotracker.utils.visualizer import read_video_from_path
from cotracker.predictor import CoTrackerPredictor

# notebooks 폴더의 trajectory_utils를 임포트하기 위한 경로 설정
sys.path.append(os.path.join(os.path.dirname(__file__), 'notebooks'))
try:
    import trajectory_utils
except ImportError:
    print("Error: 'notebooks/trajectory_utils.py' not found. Please check the file structure.")
    sys.exit(1)

def main():
    # --- 1. 설정 (Configuration) ---
    # GPU 설정
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 모델 설정
    checkpoint = './checkpoints/scaled_offline.pth'
    if not os.path.exists(checkpoint):
        print(f"Warning: Checkpoint not found at {checkpoint}")
    
    print(f"Loading CoTracker model from {checkpoint}...")
    model = CoTrackerPredictor(checkpoint=checkpoint)
    if torch.cuda.is_available():
        model = model.cuda()

    # 데이터셋 설정
    dataset_path = "/data/dmini/gr1_unified_extracted"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path {dataset_path} does not exist.")
        return

    # Task 리스트 필터링
    dataset_list = sorted([d for d in os.listdir(dataset_path) 
                          if os.path.isdir(os.path.join(dataset_path, d)) 
                          and d not in ['.cache', 'huggingface']])

    # 파라미터 설정
    VIDEO_LENGTH = 32   # 한 번에 처리할 비디오 길이 (Window Size)
    STEP_SIZE = 16      # 다음 구간으로 이동할 간격 (Stride)
    SAVE_DIR = "/data/dmini/gr1_unified_extracted"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 후처리 파라미터
    FILTER_PERCENT = 5.0
    WINDOW_SIZE = 5      # 스무딩 윈도우 크기
    RDP_EPSILON = 2.0    # RDP 허용 오차
    LINE_WIDTH = 3.0
    ALPHA = 0.5

    print(f"Dataset Path: {dataset_path}")
    print(f"Tasks to process: {len(dataset_list)}")

    # --- 2. 루프 (Tasks -> Episodes -> Chunks) ---
    for task_idx, task in enumerate(dataset_list):
        print(f"\n[{task_idx+1}/{len(dataset_list)}] Processing Task: {task}")
        
        # Task별 결과 폴더 생성 (Case별 분리 저장)
        # Case 3: Filtering + Smoothing
        save_dir_case3 = os.path.join(SAVE_DIR, task, "case3_filter_smooth")
        os.makedirs(save_dir_case3, exist_ok=True)
        
        # Case 6: Filtering + Smoothing + RDP
        save_dir_case6 = os.path.join(SAVE_DIR, task, "case6_all_best")
        os.makedirs(save_dir_case6, exist_ok=True)

        # 각 Task당 10개의 비디오 처리
        for ep_idx in range(10):
            ep_name = f"episode_{ep_idx:06d}"
            
            # 비디오 경로 구성
            # 예: /data/dmini/gr1_unified_extracted/{task}/videos/chunk-000/observation.images.ego_view/{ep_name}.mp4
            video_path = os.path.join(dataset_path, task, "videos/chunk-000/observation.images.ego_view", f"{ep_name}.mp4")
            
            if not os.path.exists(video_path):
                print(f"  Skipping {ep_name}: File not found at {video_path}")
                continue
                
            try:
                # 비디오 로드
                video_np = read_video_from_path(video_path) # (T, H, W, C)
                if video_np is None: continue
                
                # Tensor 변환: (T, H, W, C) -> (1, T, C, H, W)
                video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2)[None].float().to(device)
                total_frames = video_tensor.shape[1]
                
                print(f"  > Episode {ep_idx}: {total_frames} frames")
                
                # Sliding Window로 구간별 처리
                chunk_count = 0
                for start_frame in range(0, total_frames, STEP_SIZE):
                    end_frame = min(start_frame + VIDEO_LENGTH, total_frames)
                    
                    if end_frame - start_frame < 5:
                        continue
                    
                    # 3. 비디오 청크 추출 및 예측
                    video_chunk = video_tensor[:, start_frame:end_frame]
                    
                    # CoTracker Prediction
                    pred_tracks, pred_visibility = model(video_chunk, grid_size=30)
                    
                    # Tensor -> Numpy
                    raw_tracks = pred_tracks[0].cpu().numpy()
                    raw_visibility = pred_visibility[0].cpu().numpy()
                    bg_img = video_chunk[0, 0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                    
                    # 4. 개별 Case 처리 및 저장 함수
                    def process_and_save(save_dir, tracks, vis, filter_p, smooth, rdp_epsilon, label):
                        # Process
                        current_tracks = tracks.copy()
                        current_vis = vis.copy()
                        
                        # Filtering
                        if filter_p:
                            current_tracks, current_vis, _ = trajectory_utils.filter_tracks_by_length(
                                current_tracks, current_vis, top_p_percent=filter_p
                            )
                        
                        # Smoothing
                        if smooth:
                            current_tracks = trajectory_utils.smooth_tracks_moving_average(current_tracks, window_size=WINDOW_SIZE)
                            
                        # RDP
                        if rdp_epsilon:
                            final_tracks = trajectory_utils.simplify_tracks_rdp(current_tracks, epsilon=rdp_epsilon)
                        else:
                            final_tracks = current_tracks
                        
                        # Visualize (이미지 원본 크기 유지)
                        h, w = bg_img.shape[:2]
                        dpi = 100
                        fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
                        ax = plt.axes([0, 0, 1, 1]) # Axes를 Figure 전체에 꽉 채움
                        ax.set_axis_off()
                        
                        trajectory_utils.visualize_tracks_gradient(bg_img, final_tracks, ax=ax, linewidth=LINE_WIDTH, alpha=ALPHA)
                        
                        # Save
                        save_name = f"{ep_name}_frame_{start_frame}_{end_frame}.png"
                        plt.savefig(os.path.join(save_dir, save_name), dpi=dpi)
                        plt.close(fig)

                    # --- Run Case 3 (Filter + Smooth) ---
                    process_and_save(save_dir_case3, raw_tracks, raw_visibility,
                                    filter_p=FILTER_PERCENT, smooth=True, rdp_epsilon=None,
                                    label="Case 3: Filter + Smooth")

                    # --- Run Case 6 (Filter + Smooth + RDP) ---
                    process_and_save(save_dir_case6, raw_tracks, raw_visibility,
                                    filter_p=FILTER_PERCENT, smooth=True, rdp_epsilon=RDP_EPSILON,
                                    label="Case 6: Filter + Smooth + RDP")
                    
                    chunk_count += 1
                    
                print(f"    Saved {chunk_count} chunks to case3 & case6 folders")
                
            except Exception as e:
                print(f"    Error processing {ep_name}: {e}")
                import traceback
                traceback.print_exc()

    print("Batch processing completed.")

if __name__ == "__main__":
    main()
