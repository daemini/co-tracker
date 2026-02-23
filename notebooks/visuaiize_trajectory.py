import os
import glob
import torch
import numpy as np
import cv2
from PIL import Image
from cotracker.predictor import CoTrackerPredictor
from cotracker.utils.visualizer import Visualizer, read_video_from_path
import math
import matplotlib.pyplot as plt
import shutil # [추가] 폴더 삭제를 위해 추가

from tqdm import tqdm

def get_smart_queries_from_mask(mask, num_points=5):
    """
    마스크에서 무작위가 아니라 '형태적 특징'이 있는 점(손끝, 손목 등)을 찾으려 시도합니다.
    K-Means를 사용하여 마스크를 군집화하면 손가락 끝과 손바닥 중심으로 점이 퍼집니다.
    """
    # 1. 마스크 좌표 추출
    y_coords, x_coords = np.where(mask > 0)
    points = np.column_stack((x_coords, y_coords)).astype(np.float32)
    
    if len(points) == 0:
        return None

    if len(points) < num_points:
        chosen_points = points
    else:
        # 2. K-Means Clustering으로 마스크 내의 구역을 나눔 (손가락, 손바닥 등으로 분산됨)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(points, num_points, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        chosen_points = centers
    
    # centers가 바로 우리가 추적할 핵심 포인트들(Queries)
    # CoTracker는 (B, N, 3) 형태를 기대하며, 마지막 차원은 (t, x, y)여야 합니다.
    N = chosen_points.shape[0]
    t_col = np.zeros((N, 1), dtype=np.float32)
    
    # (x, y) -> (t, x, y)
    queries_txy = np.hstack((t_col, chosen_points))
    
    # (N, 3) -> (1, N, 3) (Batch 차원 추가)
    return torch.from_numpy(queries_txy)[None]

def main():
    # 1. 설정 및 초기화
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 모델 로드
    checkpoint_path = './checkpoints/scaled_offline.pth'
    if not os.path.exists(checkpoint_path):
        # 체크포인트가 없으면 다운로드 시도 (wget이 설치되어 있다고 가정)
        print("Checkpoint not found. Downloading...")
        os.makedirs('checkpoints', exist_ok=True)
        os.system(f"wget https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth -O {checkpoint_path}")

    model = CoTrackerPredictor(checkpoint=checkpoint_path).to(device)
    if torch.cuda.is_available():
        model = model.cuda()
    print("Model loaded.")

    # 데이터셋 경로 설정
    dataset_path = "/data/dmini/gr1_unified_extracted"
    
    # 파라미터 설정
    VIDEO_LENGTH = 48
    STEP_SIZE = 16
    NUM_TRACK_POINTS = 30
    OUTPUT_DIR = f'./videos_results/len{VIDEO_LENGTH}_step{STEP_SIZE}_points{NUM_TRACK_POINTS}'
    
    # [추가] 결합된 Plot 이미지를 저장할 별도의 루트 경로 설정
    # 원하는 경로로 수정하세요.
    PLOT_OUTPUT_DIR = f"/home/dmini/VLA/co-tracker/videos_results/combined_plots/len{VIDEO_LENGTH}_step{STEP_SIZE}_points{NUM_TRACK_POINTS}/" 
    
    # Visualizer 초기화
    vis = Visualizer(save_dir=OUTPUT_DIR, linewidth=3, pad_value=0, tracks_leave_trace=-1, fps=16)

    # Task 목록 가져오기
    if not os.path.exists(dataset_path):
        print(f"Dataset path not found: {dataset_path}")
        return

    dataset_list = sorted([
        d for d in os.listdir(dataset_path) 
        if os.path.isdir(os.path.join(dataset_path, d)) and d not in ['.cache', 'huggingface']
    ])
    print(f"Found tasks: {dataset_list}")

    # 2. 메인 루프
    for task in dataset_list:
        print("=======================================")
        print(f"Processing Task: {task}")
        print("=======================================")
        
        # Episode 000000 ~ 000009 순회
        for ep_idx in tqdm(range(10)):
            ep_str = f"episode_{ep_idx:06d}"
            
            base_path = os.path.join(dataset_path, task)
            mask_video_path = os.path.join(base_path, "masks_video/chunk-000/observation.images.ego_view", f"{ep_str}.mp4")
            video_path = os.path.join(base_path, "videos/chunk-000/observation.images.ego_view", f"{ep_str}.mp4")
            
            # [추가/수정] 저장할 디렉토리 경로 미리 정의 및 초기화 로직
            mask_save_dir = os.path.join(
                base_path, "trajectory_video", "chunk-000", "observation.images.ego_view", ep_str
            )

            # 기존 폴더가 있다면 삭제하고 새로 생성 (깨끗한 상태에서 시작)
            if os.path.exists(mask_save_dir):
                shutil.rmtree(mask_save_dir)
            os.makedirs(mask_save_dir, exist_ok=True)
            
            if not os.path.exists(video_path):
                print(f"Skipping {ep_str}: Video file not found at {video_path}")
                continue
                
            if not os.path.exists(mask_video_path):
                print(f"Skipping {ep_str}: Mask video file not found at {mask_video_path}")
                continue

            # 비디오 및 마스크 비디오 로드
            try:
                video_np = read_video_from_path(video_path)
                mask_video_np = read_video_from_path(mask_video_path)
            except Exception as e:
                print(f"Error reading video files: {e}")
                continue

            # (T, H, W, C) -> (1, T, C, H, W)
            video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2)[None].float().to(device)
            total_frames = video_tensor.shape[1]
            
            # 전체 비디오를 STEP_SIZE 간격으로 순회
            for start_idx in range(0, total_frames, STEP_SIZE):
                end_idx = min(start_idx + VIDEO_LENGTH, total_frames)
                
                if end_idx - start_idx < 2:
                    continue

                video_chunk = video_tensor[:, start_idx:end_idx]
                
                # 마스크 검색 로직
                mask_np = None
                found_mask_idx = -1
                max_search_range = 10
                
                search_offsets = [0]
                for i in range(1, max_search_range + 1):
                    search_offsets.append(i)
                    search_offsets.append(-i)
                    
                for offset in search_offsets:
                    check_idx = start_idx + offset
                    if 0 <= check_idx < len(mask_video_np):
                        temp_mask = mask_video_np[check_idx][:, :, 0]
                        if np.any(temp_mask > 0):
                            mask_np = temp_mask
                            found_mask_idx = check_idx
                            break
                
                if mask_np is None:
                    # [수정] 마스크가 없어서 스킵하는 경우에도 해당 구간의 첫 프레임을 저장하여 Plot에 포함되도록 함
                    # video_chunk: (1, T, 3, H, W) -> 첫 프레임 추출
                    first_frame_tensor = video_chunk[0, 0] # (3, H, W)
                    # (H, W, 3) numpy array로 변환 (0-255 range)
                    first_frame_np = first_frame_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                    
                    # "Skipped" 텍스트 추가 (cv2 사용을 위해 contiguous array로 변환)
                    first_frame_np = np.ascontiguousarray(first_frame_np)
                    # 텍스트 색상: 빨간색 (RGB 기준 (255, 0, 0))
                    cv2.putText(first_frame_np, "Skipped (No Mask)", (20, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    
                    # 저장 (다른 결과물과 동일한 네이밍 규칙 사용)
                    skip_save_path = os.path.join(mask_save_dir, f"{start_idx}_{end_idx}_skipped.png")
                    Image.fromarray(first_frame_np).save(skip_save_path)
                    
                    # print(f"Skipping chunk {start_idx}-{end_idx} of {ep_str}: Mask is empty. Saved placeholder.")
                    continue
                    
                # CoTracker 실행
                
                queries = get_smart_queries_from_mask(mask_np, num_points=NUM_TRACK_POINTS)
                
                if queries is not None:
                    queries = queries.to(device)
                    pred_tracks, pred_visibility = model(video_chunk, queries=queries)
                else:
                    # print("  Could not extract smart queries, falling back to grid.")
                    pred_tracks, pred_visibility = model(video_chunk, grid_size=30)

                # 시각화 및 저장
                segm_mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device)
                
                # mask_save_dir는 위에서 이미 정의하고 초기화했으므로 그대로 사용
                full_save_path_no_ext = os.path.join(mask_save_dir, f"{start_idx}_{end_idx}")

                try:
                    # Visualizer 경로 트릭 사용
                    prev_save_dir = vis.save_dir
                    vis.save_dir = ""
                    vis.visualize(
                        video=video_chunk,
                        tracks=pred_tracks,
                        visibility=pred_visibility,
                        filename=full_save_path_no_ext,
                        segm_mask=segm_mask,
                        opacity=1,
                        save_last_frame=True
                    )
                    vis.save_dir = prev_save_dir
                    # print(f"Saved: {full_save_path_no_ext}.mp4")
                except ValueError as e:
                    vis.save_dir = prev_save_dir
                    print(f"Visualization error for {full_save_path_no_ext}: {e}")

            # [추가] 에피소드별 청크 처리가 끝난 후, 생성된 PNG 이미지들을 모아 Subplot 이미지로 저장
            if os.path.exists(mask_save_dir):
                # 파일명(예: 0_48.png)의 앞 숫자를 기준으로 정렬
                image_files = sorted(glob.glob(os.path.join(mask_save_dir, "*.png")), 
                                   key=lambda x: int(os.path.basename(x).split('_')[0]))
                
                num_images = len(image_files)
                if num_images > 0:
                    # [수정] 저장 경로를 별도 디렉토리(PLOT_OUTPUT_DIR)로 변경
                    # 태스크 이름으로 하위 폴더 생성하여 구분
                    task_plot_dir = os.path.join(PLOT_OUTPUT_DIR, task)
                    os.makedirs(task_plot_dir, exist_ok=True)
                    
                    output_image_path = os.path.join(task_plot_dir, f"{ep_str}_combined_plot.png")
                    # print(f"  -> Creating subplot image from {num_images} images: {output_image_path}")
                    
                    # Subplot 그리드 계산 (한 줄에 4개씩 출력)
                    cols = 4
                    rows = math.ceil(num_images / cols)
                    
                    # Figure 생성
                    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
                    fig.suptitle(f"Task: {task}\nEpisode: {ep_str}", fontsize=16)
                    
                    # axes 평탄화 처리
                    if num_images == 1:
                        axes = np.array([axes])
                    if isinstance(axes, np.ndarray):
                        axes = axes.flatten()
                    elif isinstance(axes, list):
                        axes = np.array(axes).flatten()
                        
                    for i, img_path in enumerate(image_files):
                        try:
                            img = plt.imread(img_path)
                            axes[i].imshow(img)
                            axes[i].set_title(os.path.basename(img_path))
                            axes[i].axis('off')
                        except Exception as e:
                            print(f"Error reading image {img_path}: {e}")
                        
                    # 남은 빈 서브플롯 숨기기
                    if len(axes) > num_images:
                        for i in range(num_images, len(axes)):
                            axes[i].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig(output_image_path)
                    plt.close(fig)
                    # print("  -> Subplot image saved successfully.")
                else:
                    pass
                    # print(f"  -> No PNG files found to combine in {mask_save_dir}")

if __name__ == "__main__":
    main()