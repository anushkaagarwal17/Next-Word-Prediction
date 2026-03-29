import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer   #convert words to number
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

data="""Deep Learning is a subset of Machine Learning."""

tokenizer=Tokenizer()
tokenizer.fit_on_texts([data])
print(tokenizer.word_index)

total_words=len(tokenizer.word_index)+1
print("Total Words:",total_words)

input_sequences=[]
for line in data.split("\n"):
  token_list=tokenizer.texts_to_sequences([line])[0]
  for i in range(1, len(token_list)):
    n_gram_sequence=token_list[:i+1]
    input_sequences.append(n_gram_sequence)

print(input_sequences)

max_len=max([len(x) for x in input_sequences])
input_seq=np.array(pad_sequences
                   (input_sequences,
                    maxlen=max_len,
                    padding='pre'))
print(input_seq)

x=input_seq[:, :-1]
y=input_seq[:, -1]
print(x)
print('\n')
print(y)

y=to_categorical(y, num_classes=total_words)
print(y)

print(x.shape)
print(y.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

model=Sequential()
model.add(Embedding(total_words, 50, input_length=max_len-1))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

print(model.summary())
model.fit(x,y, epochs=100, verbose=1)
def predict_next_word(model,tokenizer,text,max_len):
  token_list=tokenizer.texts_to_sequences([text])[0]
  token_list=pad_sequences([token_list],
                            maxlen=max_len-1,
                            padding='pre')
  predicted=model.predict(token_list)
  prediction_word_index=np.argmax(predicted)
  prediction_word=tokenizer.index_word[prediction_word_index]
  return prediction_word

print(predict_next_word(model, tokenizer, "Deep Learning", max_len))
print(predict_next_word(model, tokenizer, "Deep learning is a", max_len))
