import whisper
from pyannote.core import Segment as PyannoteSegment
from diarization import assign_word_speakers

def transcribe_audio_segments(vad_segments, annotation, input_file):
    model = whisper.load_model("base")
    print(f"Transcribing file: {input_file}")
    options = dict(beam_size=5, best_of=5)
    translate_options = dict(task="translate", **options)
    result = model.transcribe(input_file, **translate_options)
    segments = result["segments"]

    combined_diarization = annotation

    for segment in segments:
        start_time = segment['start']
        end_time = segment['end']
        segment_range = PyannoteSegment(start_time, end_time)
        overlapping_speakers = list(combined_diarization.crop(segment_range).itertracks(yield_label=True))

        if overlapping_speakers:
            speaker_counts = {}
            for spk_segment, _, speaker in overlapping_speakers:
                if speaker not in speaker_counts:
                    speaker_counts[speaker] = 0
                speaker_counts[speaker] += spk_segment.duration

            if speaker_counts:
                most_frequent_speaker = max(speaker_counts, key=speaker_counts.get)
                segment['speaker'] = most_frequent_speaker
            else:
                segment['speaker'] = 'Unknown'
        else:
            segment['speaker'] = 'Unknown'

    transcript_result = assign_word_speakers(combined_diarization, result)
    return transcript_result
