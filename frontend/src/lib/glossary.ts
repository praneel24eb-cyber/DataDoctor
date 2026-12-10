/** Plain-language explanations used by InfoTooltips and the Methodology page (brief A6, B13.2). */
export const GLOSSARY: Record<string, { term: string; text: string }> = {
  suspicion: {
    term: 'Suspicion percentile',
    text: 'Where a row ranks by how likely its label is wrong, from 0 to 1. 1.0 means the label looks the most likely to be wrong.',
  },
  fused: {
    term: 'Fused score (rank fusion)',
    text: 'The views are combined by reciprocal-rank fusion (RRF): a row ranked high by several views gets a high fused score.',
  },
  v1: {
    term: 'V1 self-confidence',
    text: 'How unsure an out-of-fold classifier is about the given label. Out-of-fold means the row was never in that model\'s training data.',
  },
  v2: {
    term: 'V2 neighbour disagreement',
    text: 'How many of the row\'s nearest neighbours in embedding space carry a different label.',
  },
  v3: {
    term: 'V3 cross-model probe',
    text: 'Whether a classifier trained on the second embedding model also doubts the given label.',
  },
  estimated_noise: {
    term: 'Estimated noise rate',
    text: 'An estimate of the share of training labels that are wrong, from the confident joint of out-of-fold predictions. It is not a measured count.',
  },
  suspected: {
    term: 'Suspected errors',
    text: 'The top (estimated noise rate × rows) rows by fused score: what the estimate says is wrong. An estimate, not a verdict.',
  },
  auto_flag: { term: 'Auto-flagged', text: 'The views agree strongly that the label looks wrong; flagged without asking the LLM.' },
  llm_judge: { term: 'LLM judge', text: 'Rows where the views disagree are sent to a language model, within a small call budget.' },
  human_queue: { term: 'Human review', text: 'Above the review threshold but not clear-cut, so a person should look.' },
  auto_clear: { term: 'Auto-cleared', text: 'The views agree the label looks fine.' },
  out_of_fold: {
    term: 'Out-of-fold',
    text: 'Predictions for each row come from a model that did not see that row in training, so a model cannot simply memorise a wrong label.',
  },
  confident_joint: {
    term: 'Confident joint',
    text: 'A count of rows by given label and confidently predicted label; its off-diagonal share estimates the noise rate.',
  },
  review_budget: {
    term: 'Review budget',
    text: 'The share of rows a person will check, taken from the top of the suspicion ranking.',
  },
  rrf: { term: 'RRF', text: 'Reciprocal-rank fusion: each view contributes 1 / (k + rank); the sums are ranked again.' },
  router: {
    term: 'Router',
    text: 'Sends each scored row to one bucket: auto-flag, LLM judge, human review or auto-clear, using the fused score and how much the views disagree.',
  },
  mock_llm: {
    term: 'Mock LLM (placeholder)',
    text: 'An offline stand-in for a real LLM. Its rationales are placeholders, not real judgements.',
  },
  hygiene: {
    term: 'Data hygiene',
    text: 'Exact and near duplicates, train/test leakage and duplicate texts with conflicting labels.',
  },
  holdout: {
    term: 'Holdout from your labels',
    text: 'Without a test split, 20% of your rows are held out to measure accuracy. Those labels may themselves contain errors.',
  },
}
