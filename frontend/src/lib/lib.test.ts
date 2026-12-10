import { describe, expect, it } from 'vitest'
import { BUCKET_COLORS, BUCKETS, CHART_PALETTE, bucketColor, bucketLabel, classColor } from './colors'
import { fmtBytes, fmtInt, fmtPct, fmtScore, fmtUsd, truncate } from './format'
import { canSwitchMode, effectiveMode, findGroundTruth, isForbiddenKey, showsGroundTruth, stripGroundTruth } from './mode'

describe('formatters', () => {
  it('formats counts, percentages and scores; missing values show a dash', () => {
    expect(fmtInt(12345.6)).toBe('12,346')
    expect(fmtInt(null)).toBe('–')
    expect(fmtPct(0.1234)).toBe('12.3%')
    expect(fmtPct(0.5, 0)).toBe('50%')
    expect(fmtPct(undefined)).toBe('–')
    expect(fmtScore(0.913)).toBe('0.91')
    expect(fmtUsd(0)).toBe('$0.00')
    expect(fmtUsd(0.004)).toBe('< $0.01')
    expect(fmtUsd(1.239)).toBe('$1.24')
    expect(fmtBytes(2048)).toBe('2.0 KB')
    expect(truncate('abcdefghij', 5).length).toBeLessThanOrEqual(6)
  })
})

describe('colour maps', () => {
  it('gives every route bucket a colour and a plain-language label', () => {
    for (const b of BUCKETS) {
      expect(BUCKET_COLORS[b]).toMatch(/^#[0-9A-F]{6}$/i)
      expect(bucketLabel(b).length).toBeGreaterThan(3)
      expect(bucketColor(b)).toBe(BUCKET_COLORS[b])
    }
    expect(bucketLabel('auto_flag')).toBe('Auto-flagged')
  })
  it('colours classes by their position, and the same class always gets the same colour', () => {
    const names = ['finance', 'health', 'sport', 'travel']
    expect(classColor(names, 'health')).toBe(CHART_PALETTE[1])
    expect(classColor(names, 'health')).toBe(classColor([...names], 'health'))
    expect(classColor(names, 'unknown')).toBe('#9AA5B1')
  })
})

describe('mode gating', () => {
  it('strips every ground-truth key at any depth and keeps the rest', () => {
    const input = {
      n: 3,
      true_label_name: 'a',
      rows: [{ id: 1, is_noisy: true, nested: { true_noise_rate: 0.2, keep: 'x' } }],
      accuracy_oracle_fix: null,
      auroc: 0.9,
    }
    const out = stripGroundTruth(input)
    expect(out).toEqual({ n: 3, rows: [{ id: 1, nested: { keep: 'x' } }] })
    expect(findGroundTruth(input).length).toBeGreaterThanOrEqual(4)
    expect(findGroundTruth(out)).toEqual([])
    expect(isForbiddenKey('suggested_label_name')).toBe(false)
  })
  it('a Real-Use run can never be shown with ground truth; a Benchmark run follows the preference', () => {
    expect(effectiveMode('real-use', 'benchmark')).toBe('real-use')
    expect(effectiveMode('benchmark', 'real-use')).toBe('real-use')
    expect(effectiveMode('benchmark', 'benchmark')).toBe('benchmark')
    expect(canSwitchMode('real-use')).toBe(false)
    expect(canSwitchMode('benchmark')).toBe(true)
    expect(showsGroundTruth('real-use')).toBe(false)
  })
})
