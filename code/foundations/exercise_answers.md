# Foundation exercise answers

These answers cover the “Try it” tasks at the end of Chapters 1 to 11. They are also printed in the book. Write a prediction before consulting them.

## Chapter 1

1. MAE is 2 and MSE is 16. Doubling the outlier doubles MAE and quadruples MSE.
2. Choosing a learning rate uses validation feedback to select a model. A final test set must remain outside that selection process.
3. The program only searches a supplied family. Competing physical hypotheses, independent predictions and interventions would be stronger evidence for the family itself.

## Chapter 2

1. Orthogonal nonzero vectors have cosine zero. A zero vector makes the denominator zero, so cosine is undefined.
2. Identical logit rows yield identical probability rows, each normalized independently.
3. False-positive rate is 8/80 = 10%. Flagged fraction is 26/100 = 26%.
4. The derivative is 6(3x−1), giving 30 at x=2.
5. Both result and bias-added result have shape [2,3,5]. Matrix multiplication contracts the width-4 axis. Broadcasting repeats the bias across batch and time.

## Chapter 3

1. The two contributions are 4 and 3, totaling 7.
2. Two affine layers with no intervening nonlinearity remain an affine map. A thresholded affine output cannot separate XOR.
3. The scalar example's weight derivative is approximately −0.16468. Central differences should approach it before floating-point cancellation dominates.

## Chapter 4

1. At η=.1 the steep coordinate is −1.5, then 2.25. At η=.04 it is zero after the first step and remains zero.
2. AdamW shrinks the parameter directly. With a zero initial data gradient its moment buffers remain zero. Adding λw to the gradient changes both Adam moment buffers.
3. This experiment depends on the chosen excessive rate. Report all seeds and finite-value failures. A fixed outcome is not implied.

## Chapter 5

1. The vectors become (0,1) and (−1,0). Both dot products are zero.
2. For (1,1) and (1,0), cosine changes from 1/√2 to 2/√5 after scaling the first coordinate by two.
3. KL is zero. The approximate posterior matches the prior, but may carry no information about the input.

## Chapter 6

1. NFC é has one code point and two UTF-8 bytes. Decomposed e plus combining acute has two code points and three bytes. NFC can map them to the same spelling.
2. The toy helper preserves literal bytes and gives them no protocol meaning. A production tokenizer may reserve a special ID, so its parsing policy must be tested separately.
3. Report the exact held-out text and tokenizer. Bytes per token can differ without implying an implementation bug.

## Chapter 7

1. With h=(1−z)h_old+z h_candidate, z=0 retains the old state and z=1 replaces it with the candidate.
2. Inputs (2,4,1), targets (4,1,3).
3. The carried state value remains. The detached computation graph prevents derivatives into earlier chunks.

## Chapter 8

1. Scores [2,4,3,3], concatenated output [2,3,32].
2. Apply the same permutation to Q, K and V. Unmasked outputs follow it. Keeping a causal mask fixed changes which pairs are visible, breaking the general permutation symmetry.
3. All four valid key positions, including the newly appended position.

## Chapter 9

1. The rotated vector is (0,1), with length one.
2. Use identical content vectors and shift all position IDs by the same offset. The score matrices should agree to floating-point tolerance.
3. Cached keys already contain rotations from the old base. New queries rotated with another base no longer implement the intended relative-position relation.

## Chapter 10

1. 3×16×32 = 1,536 weights before any biases.
2. Q and O contain 256 weights each. K and V contain 128 each. Total 768.
3. Both uses are functions of the same parameter. Reverse-mode differentiation must add their contributions.

## Chapter 11

1. The diagonal causal visibility allows the model to see each input token. Predicting that same token permits copying and fails to test next-token learning.
2. Earlier logits remain fixed under the causal mask. Test in evaluation mode and allow numerical tolerance.
3. Cached and full-prefix logits should agree. Resetting learned or rotary position IDs changes the computation and breaks parity.
