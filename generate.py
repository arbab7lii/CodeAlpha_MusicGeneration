import os
import numpy as np
from music21 import corpus, note, chord, stream, instrument
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

print("Loading MIDI data from music21 corpus...")

notes = []
pieces = corpus.getComposer('bach')[:5]

for piece_path in pieces:
    midi = corpus.parse(piece_path)
    parts = midi.flatten().notes
    for element in parts:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print(f"Total notes extracted: {len(notes)}")

pitches     = sorted(set(notes))
note_to_int = {n: i for i, n in enumerate(pitches)}
int_to_note = {i: n for i, n in enumerate(pitches)}
n_vocab     = len(pitches)
SEQ_LEN     = 50

X, y = [], []
for i in range(len(notes) - SEQ_LEN):
    X.append([note_to_int[n] for n in notes[i:i+SEQ_LEN]])
    y.append(note_to_int[notes[i+SEQ_LEN]])

X = np.reshape(X, (len(X), SEQ_LEN, 1)) / float(n_vocab)
y = to_categorical(y, num_classes=n_vocab)

print(f"Training samples: {len(X)} | Vocabulary: {n_vocab}")

model = Sequential([
    LSTM(256, input_shape=(SEQ_LEN, 1), return_sequences=True),
    Dropout(0.3),
    LSTM(256),
    Dropout(0.3),
    Dense(n_vocab, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam')
model.summary()

print("\nTraining model (this will take a few minutes)...")
model.fit(X, y, epochs=50, batch_size=64, verbose=1)

print("\nGenerating music...")
start  = np.random.randint(0, len(X) - 1)
pattern = list(X[start].flatten() * n_vocab)
output  = []

for _ in range(200):
    inp = np.reshape(pattern, (1, SEQ_LEN, 1)) / float(n_vocab)
    pred  = model.predict(inp, verbose=0)
    idx   = np.argmax(pred)
    output.append(int_to_note[idx])
    pattern.append(idx)
    pattern = pattern[1:]

print("Converting to MIDI...")
offset  = 0
midi_notes = []

for pattern in output:
    if '.' in pattern:
        c = chord.Chord([int(n) for n in pattern.split('.')])
        c.offset = offset
        midi_notes.append(c)
    else:
        n = note.Note(pattern)
        n.offset = offset
        n.storedInstrument = instrument.Piano()
        midi_notes.append(n)
    offset += 0.5

midi_stream = stream.Stream(midi_notes)
midi_stream.write('midi', fp='generated_music.mid')
print("Done! Saved as generated_music.mid")