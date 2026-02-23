
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
import scipy.ndimage

def calculate_cumulative_arc_length(tracks):
    """
    Calculate the cumulative arc length of tracks.
    
    Args:
        tracks: numpy array of shape (T, N, 2) or (N, T, 2) depending on convention.
                Here assuming (T, N, 2) as per CoTracker output, but we usually compute per track.
                Actually CoTracker output is (B, T, N, 2). We usually process one batch at a time or squeeze B.
                Let's assume input is (T, N, 2).
    
    Returns:
        lengths: numpy array of shape (N,)
    """
    # tracks: (T, N, 2)
    # Calculate difference between consecutive points
    diffs = tracks[1:] - tracks[:-1] # (T-1, N, 2)
    # Calculate Euclidean distance for each step
    dists = np.linalg.norm(diffs, axis=2) # (T-1, N)
    # Sum up distances to get ARC length
    lengths = np.sum(dists, axis=0) # (N,)
    return lengths

def filter_tracks_by_length(tracks, visibility=None, top_p_percent=None):
    """
    Filter tracks to keep only the top p% by cumulative arc length.
    
    Args:
        tracks: numpy array (T, N, 2)
        visibility: numpy array (T, N) or None
        top_p_percent: float, top percentage to keep (e.g., 20.0 for top 20%)
        
    Returns:
        filtered_tracks: numpy array (T, M, 2)
        filtered_visibility: numpy array (T, M)
        indices: indices of kept tracks
    """
    lengths = calculate_cumulative_arc_length(tracks)
    
    if top_p_percent is not None:
        # Calculate threshold
        k = int(len(lengths) * (top_p_percent / 100.0))
        if k == 0: k = 1
        # Get indices of top k tracks
        indices = np.argsort(lengths)[-k:]
    else:
        indices = np.arange(len(lengths))
        
    filtered_tracks = tracks[:, indices]
    if visibility is not None:
        filtered_visibility = visibility[:, indices]
    else:
        filtered_visibility = None
        
    return filtered_tracks, filtered_visibility, indices

def smooth_tracks_moving_average(tracks, window_size=5):
    """
    Apply moving average smoothing to tracks.
    
    Args:
        tracks: numpy array (T, N, 2)
        window_size: int, size of the smoothing window
        
    Returns:
        smoothed_tracks: numpy array (T, N, 2)
    """
    T, N, D = tracks.shape
    smoothed_tracks = np.zeros_like(tracks)
    
    # Apply filter along time axis (axis 0)
    for n in range(N):
        for d in range(D):
            # reflect mode helps with boundaries
            smoothed_tracks[:, n, d] = scipy.ndimage.uniform_filter1d(tracks[:, n, d], size=window_size, mode='reflect')
            
    return smoothed_tracks

def rdp(points, epsilon):
    """
    Ramer-Douglas-Peucker algorithm to simplify a polyline.
    
    Args:
        points: numpy array (T, 2)
        epsilon: float, tolerance
        
    Returns:
        simplified_points: numpy array (M, 2)
    """
    dmax = 0.0
    index = 0
    end = len(points) - 1
    
    for i in range(1, end):
        d = point_line_distance(points[i], points[0], points[end])
        if d > dmax:
            index = i
            dmax = d
            
    if dmax > epsilon:
        # Recursive call
        rec_results1 = rdp(points[:index+1], epsilon)
        rec_results2 = rdp(points[index:], epsilon)
        
        # Build the result list
        result = np.vstack((rec_results1[:-1], rec_results2))
    else:
        result = np.vstack((points[0], points[end]))
        
    return result

def point_line_distance(point, start, end):
    """
    Calculate perpendicular distance from a point to a line defined by start and end points.
    """
    if np.all(start == end):
        return np.linalg.norm(point - start)
    
    n = np.abs(np.cross(end - start, start - point))
    d = np.linalg.norm(end - start)
    return n / d

def simplify_tracks_rdp(tracks, epsilon=2.0):
    """
    Apply RDP to a list of tracks.
    
    Args:
        tracks: numpy array (T, N, 2)
        epsilon: float
        
    Returns:
        simplified_tracks: list of numpy arrays, each with shape (M_i, 2)
    """
    T, N, D = tracks.shape
    simplified_tracks = []
    
    for n in range(N):
        track = tracks[:, n]
        # Remove [0,0] points often used for padding/invalid if any (optional, depends on implementation)
        # Assuming CoTracker tracks are dense.
        
        simplified = rdp(track, epsilon)
        simplified_tracks.append(simplified)
        
    return simplified_tracks

def visualize_tracks_gradient(image, tracks, alpha=0.7, linewidth=2, cmap_name='jet', ax=None):
    """
    Visualize tracks with time-encoded gradient on an image.
    
    Args:
        image: numpy array (H, W, 3) - background image
        tracks: list of numpy arrays (each M_i, 2) or numpy array (T, N, 2)
        ax: matplotlib axes object (optional)
        
    Returns:
        ax: matplotlib axes
    """
    H, W, C = image.shape
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10 * H / W))
    
    ax.imshow(image)
    ax.set_axis_off()
    
    # Create colormap
    cmap = plt.get_cmap(cmap_name)
    
    if isinstance(tracks, np.ndarray):
        # Convert (T, N, 2) to list format for unified processing
        # Need to handle (T, N, 2) -> list of (T, 2)
        T, N, _ = tracks.shape
        track_list = [tracks[:, n] for n in range(N)]
    else:
        track_list = tracks
        
    for track in track_list:
        # track is (M, 2)
        x = track[:, 0]
        y = track[:, 1]
        
        # Check if track is effectively empty
        if len(x) < 2:
            continue
            
        # Create segments for gradient
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        # Time values normalized 0-1
        t = np.linspace(0, 1, len(x))
        
        # Create LineCollection
        lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0, 1), alpha=alpha)
        lc.set_array(t)
        lc.set_linewidth(linewidth)
        ax.add_collection(lc)
        
        # Add start/end points
        # Start (Blue-ish in jet/cool)
        # End (Red-ish)
        # Actually gradient line is enough, but user mentioned Arrow & Dots for RDP
        # For gradient line option, usually just line is fine.
        
    # plt.tight_layout() # Only if we created the figure
    return ax

def visualize_tracks_arrows_dots(image, tracks, color='red', linewidth=2):
    """
    Visualize tracks with dots at waypoints and arrow at the end.
    
    Args:
        image: numpy array (H, W, 3)
        tracks: list of numpy arrays
    """
    H, W, C = image.shape
    
    fig, ax = plt.subplots(figsize=(10, 10 * H / W))
    ax.imshow(image)
    ax.set_axis_off()
    
    if isinstance(tracks, np.ndarray):
        T, N, _ = tracks.shape
        track_list = [tracks[:, n] for n in range(N)]
    else:
        track_list = tracks
        
    for track in track_list:
        x = track[:, 0]
        y = track[:, 1]
        
        if len(x) < 2:
            continue
            
        # Draw line
        ax.plot(x, y, color=color, linewidth=linewidth, alpha=0.7)
        
        # Draw dots at keypoints
        ax.scatter(x, y, color=color, s=linewidth*5, zorder=2)
        
        # Draw arrow at the end
        ax.arrow(x[-2], y[-2], x[-1]-x[-2], y[-1]-y[-2], 
                 head_width=linewidth*3, head_length=linewidth*3, fc=color, ec=color)
                 
    plt.tight_layout()
    return fig
