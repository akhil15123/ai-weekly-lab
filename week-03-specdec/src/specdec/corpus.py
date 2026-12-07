"""A small original corpus for demos and benchmarks."""

CORPUS = """\
a language model predicts the next token from the tokens before it. a large model predicts well but
every step costs a full forward pass. a small model predicts worse but runs fast. speculative decoding
lets the small model guess several tokens ahead and asks the large model to check all of the guesses
in a single pass. when the guesses are good the large model accepts most of them and the text comes
out faster. when the guesses are bad the large model rejects them and resamples, so the text is never
worse than what the large model would have written on its own. the trick is in the acceptance rule.
each guessed token is kept with probability equal to the ratio of the large model probability to the
small model probability, capped at one. after a rejection the replacement is drawn from the leftover
probability mass where the large model wanted more than the small model offered. this keeps the
output distribution exactly equal to the large model distribution. the speed up depends on how often
the two models agree, on how many tokens are guessed per round, and on how cheap the small model is.
guessing too few tokens wastes the parallel check. guessing too many wastes draft work on tokens that
will be thrown away. the best number of guesses grows with the acceptance rate. in practice teams pick
a draft model from the same family as the target, or train a small head on the target model itself,
so that the two models agree as often as possible on easy tokens like spaces, punctuation and common
word endings, and disagree mostly on the hard tokens where the large model earns its cost.
"""
