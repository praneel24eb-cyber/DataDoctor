import { Callout } from '../components/Banners'
import { Card, SectionTitle } from '../components/Card'
import { PageHeader } from '../components/PageHeader'
import { PipelineDiagram } from '../components/PipelineDiagram'
import { GLOSSARY } from '../lib/glossary'

const VIEWS = [
  { title: 'V1: self-confidence', text: 'A classifier is trained on part of the data and asked about the rest. If it is quite sure a row belongs to a different class than its label, that row is suspicious. Predictions are always out-of-fold, so the model never saw the row it is judging.' },
  { title: 'V2: neighbour disagreement', text: 'Rows with similar meaning should usually share a label. If most of a row\'s nearest neighbours carry another label, the row\'s own label is suspicious.' },
  { title: 'V3: cross-model probe', text: 'The same question asked with a second, different embedding model. Two models agreeing that a label looks wrong is stronger evidence than one.' },
]

export default function Help() {
  return (
    <>
      <PageHeader title="Methodology and Help" description="How DataDoctor decides which labels look wrong, and how to read what it shows you." />
      <Card className="mb-6">
        <SectionTitle>How it works</SectionTitle>
        <div className="mb-4"><PipelineDiagram /></div>
        <div className="grid gap-4 md:grid-cols-3">
          {VIEWS.map((v) => (
            <div key={v.title} className="rounded-button border border-line p-4">
              <h3 className="mb-1 text-sm font-semibold">{v.title}</h3>
              <p className="text-[13px] text-muted">{v.text}</p>
            </div>
          ))}
        </div>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          <div>
            <h3 className="mb-1 text-sm font-semibold">Rank fusion</h3>
            <p className="text-[13px] text-muted">Each view ranks every row. The ranks are combined (reciprocal-rank fusion), so a row that several views rank high rises to the top, and no single view can dominate.</p>
          </div>
          <div>
            <h3 className="mb-1 text-sm font-semibold">The router</h3>
            <p className="text-[13px] text-muted">When the views agree strongly the row is flagged or cleared automatically. Where they disagree, the row is a candidate for the LLM judge, within a small call budget. The rest waits in the human queue. Nothing is ever changed without your export choice.</p>
          </div>
        </div>
      </Card>

      <Card className="mb-6">
        <SectionTitle>Glossary</SectionTitle>
        <dl className="grid gap-x-8 gap-y-3 md:grid-cols-2" data-testid="glossary">
          {Object.entries(GLOSSARY).map(([k, g]) => (
            <div key={k}>
              <dt className="text-sm font-semibold">{g.term}</dt>
              <dd className="text-[13px] text-muted">{g.text}</dd>
            </div>
          ))}
        </dl>
      </Card>

      <Card>
        <SectionTitle>Limits to keep in mind</SectionTitle>
        <ul className="list-disc space-y-1.5 pl-5 text-sm">
          <li>DataDoctor works on text. Other kinds of data are not supported.</li>
          <li>The noise rate and the number of suspected errors are estimates. On your own data nobody knows the true values.</li>
          <li>A flagged label is a suspect, not a verdict. A person or a trusted source should decide.</li>
          <li>An LLM can be wrong too. Its suggestions are shown with their confidence and are never applied unless you choose an export policy that does so.</li>
          <li>The mock LLM is an offline placeholder: its rationales are not real judgements.</li>
        </ul>
        <div className="mt-4"><Callout tone="info">Everything runs on this computer. A file leaves it only if you choose a live LLM provider, and then only the text of the rows sent to that provider.</Callout></div>
      </Card>
    </>
  )
}
