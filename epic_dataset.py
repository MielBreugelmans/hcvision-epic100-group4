from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchcodec.decoders import VideoDecoder


class EpicKitchensDataset(Dataset):
    def __init__(self, annotations_df, folder_path, transform=None, submission=False):
        self.df = annotations_df.reset_index(drop=True)
        self.root = Path(folder_path)
        self.transform = transform
        self.submission = submission
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self.root / row["participant_id"] / row["video_id"] / f"{row['narration_id']}.mp4"
        decoder = VideoDecoder(str(path), device="cpu")
        frames = decoder.get_all_frames().data.float() / 255.0
        if self.transform is not None:
            frames = self.transform(frames)
        if self.submission:
            return {
                "frames": frames,
                "video_id": str(row["video_id"]),
                "narration_id": str(row["narration_id"]),
            }
        else:
            return {
                "frames": frames,
                "verb_label": int(row["verb_class"]),
                "noun_label": int(row["noun_class"]),
                "video_id": str(row["video_id"]),
            }