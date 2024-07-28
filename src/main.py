import os
import tempfile
from convert_to_wav import convert_to_wav
from vad import process_vad
from diarization import diarize_audio_segments, convert_diarization_df_to_annotation
from transcription import transcribe_audio_segments

def main(input_file):
    with tempfile.TemporaryDirectory() as tmpdirname:
        input_filename = os.path.basename(input_file).replace(".mp3", ".wav")
        wav_file = os.path.join(tmpdirname, input_filename)

        print(f"Converting {input_file} to {wav_file}")
        convert_to_wav(input_file, wav_file)
        if not os.path.exists(wav_file):
            raise RuntimeError(f"Failed to convert {input_file} to WAV file.")

        print(f"Conversion complete: {wav_file}")

        print(f"Performing VAD on {wav_file}")
        vad_segments, audio_data = process_vad(wav_file)
        print(f"VAD segments:")
        for start, end in vad_segments:
            print(f"Segment: {start:.2f}s to {end:.2f}s")

        print("Performing speaker diarization on the entire audio...")
        diarization_segments = diarize_audio_segments(wav_file)
        print("Diarized segments:")
        for _, row in diarization_segments.iterrows():
            print(f"Segment: {row['start']:.2f}s to {row['end']:.2f}s, Speaker: {row['speaker']}")

        annotation = convert_diarization_df_to_annotation(diarization_segments)

        print(f"Transcribing audio with speaker assignment...")
        transcriptions = transcribe_audio_segments(vad_segments, annotation, wav_file)
        print("Transcription complete")

        display_speaker_wise(transcriptions)

def display_speaker_wise(transcriptions):
    segments = transcriptions.get('segments', [])
    for segment in segments:
        if isinstance(segment, dict):
            speaker = segment.get('speaker', 'Unknown')
            print(f"[{segment['start']:.2f} - {segment['end']:.2f}] Speaker {speaker}: {segment['text']}")
        else:
            print(f"Unexpected segment type: {type(segment)}, value: {segment}")

if __name__ == "__main__":
    import sys
    input_audio = sys.argv[1]
    if not os.path.isfile(input_audio):
        print(f"Input file {input_audio} does not exist")
    else:
        print(f"Input file {input_audio} found")
        main(input_audio)
