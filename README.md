# Music Generation with AI — CodeAlpha Internship Task 3

AI-generated music using LSTM deep learning and Bach MIDI corpus.

## Features
- Extracts note sequences from Bach MIDI files using music21
- Trains a 2-layer LSTM neural network on note patterns
- Generates 200-note original music sequences
- Exports output as a playable MIDI file
- Playback support via pygame

## Technologies Used
- Python 3.13
- TensorFlow / Keras (LSTM model)
- music21 (MIDI parsing & generation)
- NumPy
- pygame (audio playback)

## How to Run

### Install dependencies
pip install -r requirements.txt

### Generate music
python generate.py

### Play generated music
python play.py

## Output
Generated MIDI saved as `generated_music.mid`

## Author
arbab7lii — CodeAlpha AI Internship