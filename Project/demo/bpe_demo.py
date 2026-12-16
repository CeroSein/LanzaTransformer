# BPE (Byte Pair Encoding) demo
# Idea: count neighbouring pairs, glue the most common one, repeat.

text = "hat hat hit"

# Start: split every word into single letters
words = [list(word) for word in text.split()]
print("Start:", words)

while True:
    # Step 1: count every pair of neighbouring pieces
    pairs = {}
    for word in words:
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pairs[pair] = pairs.get(pair, 0) + 1

    # Stop if there are no pairs left
    if not pairs:
        break

    # Step 2: pick the most common pair (on a tie, the first one found)
    best = max(pairs, key=pairs.get)

    # Stop if the best pair appears only once
    if pairs[best] < 2:
        break

    print("\nPair counts:", pairs)
    print("Glue:", best, "-> " + best[0] + best[1])

    # Step 3: glue that pair together in every word
    for word in words:
        i = 0
        while i < len(word) - 1:
            if (word[i], word[i + 1]) == best:
                word[i:i + 2] = [word[i] + word[i + 1]]
            i += 1

    print("Words now:", words)

print("\nFinal pieces:", words)