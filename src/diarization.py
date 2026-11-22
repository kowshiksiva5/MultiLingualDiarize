import os
import torch
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment as PyannoteSegment
import pandas as pd

class Segment:
    def __init__(self, start, end, speaker=None):
        self.start = start
        self.end = end
        self.speaker = speaker

    def __lt__(self, other):
        return (self.start, self.end) < (other.start, other.end)

    def __le__(self, other):
        return (self.start, self.end) <= (other.start, other.end)

    def __gt__(self, other):
        return (self.start, self.end) > (other.start, other.end)

    def __ge__(self, other):
        return (self.start, self.end) >= (other.start, other.end)

    def __eq__(self, other):
        return (self.start, self.end) == (other.start, other.end)

    def __ne__(self, other):
        return (self.start, self.end) != (other.start, other.end)

    def __hash__(self):
        return hash((self.start, self.end))

def diarize_audio_segments(input_file):
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token is None or not hf_token.strip():
        raise RuntimeError(
            "Missing required environment variable: HF_TOKEN"
        )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    diarization = pipeline(input_file)
    diarize_df = pd.DataFrame(diarization.itertracks(yield_label=True), columns=['segment', 'label', 'speaker'])
    diarize_df['start'] = diarize_df['segment'].apply(lambda x: x.start)
    diarize_df['end'] = diarize_df['segment'].apply(lambda x: x.end)
    return diarize_df

def convert_diarization_df_to_annotation(diarize_df):
    annotation = Annotation()
    for _, row in diarize_df.iterrows():
        segment = PyannoteSegment(row['start'], row['end'])
        annotation[segment, "_"] = row['speaker']  # Adding a dummy track "_"
    return annotation

def assign_word_speakers(annotation, transcript_result, fill_nearest=False):
    transcript_segments = transcript_result["segments"]
    for seg in transcript_segments:
        start_time = seg['start']
        end_time = seg['end']
        segment_range = PyannoteSegment(start_time, end_time)
        overlapping_speakers = list(annotation.crop(segment_range).itertracks(yield_label=True))

        if not fill_nearest:
            overlapping_speakers = [s for s in overlapping_speakers if s[0].duration > 0]
        
        if len(overlapping_speakers) > 0:
            speaker_counts = {}
            for spk_segment, _, speaker in overlapping_speakers:
                if speaker not in speaker_counts:
                    speaker_counts[speaker] = 0
                speaker_counts[speaker] += spk_segment.duration

            most_frequent_speaker = max(speaker_counts, key=speaker_counts.get)
            seg["speaker"] = most_frequent_speaker
        else:
            seg["speaker"] = 'Unknown'
        
        if 'words' in seg:
            for word in seg['words']:
                if 'start' in word:
                    word_start = word['start']
                    word_end = word['end']
                    word_range = PyannoteSegment(word_start, word_end)
                    overlapping_speakers = list(annotation.crop(word_range).itertracks(yield_label=True))
                    if not fill_nearest:
                        overlapping_speakers = [s for s in overlapping_speakers if s[0].duration > 0]
                    if len(overlapping_speakers) > 0:
                        speaker_counts = {}
                        for spk_segment, _, speaker in overlapping_speakers:
                            if speaker not in speaker_counts:
                                speaker_counts[speaker] = 0
                            speaker_counts[speaker] += spk_segment.duration
                        most_frequent_speaker = max(speaker_counts, key=speaker_counts.get)
                        word["speaker"] = most_frequent_speaker
                    else:
                        word["speaker"] = 'Unknown'
        
    return transcript_result            
