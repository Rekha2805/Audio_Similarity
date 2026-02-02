import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine

AUDIO_1_PATH = "audio/audio2.mp4"
AUDIO_2_PATH = "audio/helooo.aac"

# Load audio
audio1, sr = librosa.load(AUDIO_1_PATH, sr=22050)
audio2, sr = librosa.load(AUDIO_2_PATH, sr=22050)

# Normalize audio
audio1 = librosa.util.normalize(audio1)
audio2 = librosa.util.normalize(audio2)

# Extract MFCC features
mfcc1 = librosa.feature.mfcc(y=audio1, sr=sr, n_mfcc=13)
mfcc2 = librosa.feature.mfcc(y=audio2, sr=sr, n_mfcc=13)

# Mean MFCC vectors
mfcc1_mean = np.mean(mfcc1, axis=1)
mfcc2_mean = np.mean(mfcc2, axis=1)

# Similarity score
similarity_score = 1 - cosine(mfcc1_mean, mfcc2_mean)
similarity_percentage = similarity_score * 100

print("\n==============================")
print(f"🎧 Audio Similarity: {similarity_percentage:.2f}%")
print("==============================\n")

# ---------------- TIME DOMAIN ----------------
plt.figure(figsize=(10, 4))
plt.plot(audio1, label="Audio 1", alpha=0.7)
plt.plot(audio2, label="Audio 2", alpha=0.7)
plt.title(f"Time Domain Comparison\nSimilarity: {similarity_percentage:.2f}%")
plt.xlabel("Time (samples)")
plt.ylabel("Amplitude")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------- MFCC AUDIO 1 ----------------
plt.figure(figsize=(10, 4))
librosa.display.specshow(mfcc1, x_axis='time', sr=sr)
plt.colorbar()
plt.title("MFCC - Audio 1")
plt.ylabel("MFCC Coefficients")
plt.tight_layout()
plt.show()

# ---------------- MFCC AUDIO 2 ----------------
plt.figure(figsize=(10, 4))
librosa.display.specshow(mfcc2, x_axis='time', sr=sr)
plt.colorbar()
plt.title("MFCC - Audio 2")
plt.ylabel("MFCC Coefficients")
plt.tight_layout()
plt.show()

# ---------------- FREQUENCY DOMAIN ----------------
D1 = np.abs(librosa.stft(audio1))
D2 = np.abs(librosa.stft(audio2))

plt.figure(figsize=(10, 4))
plt.plot(np.mean(D1, axis=1), label="Audio 1")
plt.plot(np.mean(D2, axis=1), label="Audio 2")
plt.title(f"Frequency Domain Comparison\nSimilarity: {similarity_percentage:.2f}%")
plt.xlabel("Frequency Bin")
plt.ylabel("Magnitude")
plt.legend()
plt.tight_layout()
plt.show()
