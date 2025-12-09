import sys
import numpy as np
import mlx.core as mx
from pathlib import Path
import json

# Add parakeet-mlx to path
sys.path.append("../reference/parakeet-mlx")

from parakeet_mlx.audio import load_audio, get_logmel, PreprocessArgs

def dump_features(audio_path, output_path):
    print(f"Processing {audio_path}...")
    
    SAMPLE_RATE = 16000
    
    # Load audio
    audio = load_audio(Path(audio_path), SAMPLE_RATE)
    print(f"Audio shape: {audio.shape}")
    
    # Correctly initialize with 128 features
    args = PreprocessArgs(
        sample_rate=SAMPLE_RATE,
        normalize="per_feature",
        window_size=0.025,
        window_stride=0.01,
        window="hann", 
        features=128,  # Correct
        n_fft=512,
        dither=0.0,
        pad_to=0,
        pad_value=0.0,
        preemph=0.97,
        mag_power=2.0
    )
    
    mels = get_logmel(audio, args)
    print(f"Mel shape: {mels.shape}")
    
    mels_np = np.array(mels)
    
    data = {
        "audio_len": audio.shape[0],
        "mel_shape": mels.shape,
        "audio_start": np.array(audio[:20]).tolist(),
        "audio_end": np.array(audio[-20:]).tolist(),
        "mel_first_5": mels_np[0, :5, :5].tolist(), 
        "mel_last_5": mels_np[0, -5:, :5].tolist(),
        "full_mel_last_frame": mels_np[0, -1, :].tolist()
    }
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Dumped to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python dump_feats.py <audio_wav> <output_json>")
        sys.exit(1)
        
    dump_features(sys.argv[1], sys.argv[2])