## how computer tell two think are similar 

as we know computer can not understand the ```mening```  it will compare with number . so each will become list of number called vector. sentence with near by vector are similer meaning.
```
vectors = np.array([
    [1.0, 1.0],
    [1.2, 0.9],
    [8.0, 8.0],
    [8.1, 7.8],
    [4.0, 4.0],
], dtype="float32")
```
first tw vector are similar number those two are same next two same along with that last one is different it's not maching any. 

# faiss 

will give most similar word even when we have thousend of text it look for the meaning not similar word.
```
1. EMBED    text  ->  vector (list of numbers)      [embedding model]
2. STORE    vectors -> index                        [IndexFlatL2 + add()]
3. SEARCH   query vector -> k nearest vectors       [search(query, k)]
4. MAP      ids -> original text                    [ Python list]
```
indexFlatL2

384 = how many numbers describe each sentence,