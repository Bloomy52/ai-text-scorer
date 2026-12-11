import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { type HumanRates, humanShare, shareInWords } from '../src/odds.ts'

const pool = (perMille: number[]) => ({ n: 100, perMille })
const ramp = (scale: number) => Array.from({ length: 101 }, (_, s) => Math.round((1000 - 10 * s) * scale))
const FAKE: HumanRates = {
  core: [
    { maxWords: 100, familiar: pool(ramp(1)), outside: pool(ramp(1)) },
    { maxWords: 1e9, familiar: pool(ramp(0.5)), outside: pool(ramp(1)) },
  ],
  enhanced: [],
}

test('human share picks the length bucket and reports a range', () => {
  assert.deepEqual(humanShare(FAKE, 'core', 80, 40), { low: 60, high: 60 })
  assert.deepEqual(humanShare(FAKE, 'core', 400, 40), { low: 30, high: 60 })
  assert.deepEqual(humanShare(FAKE, 'core', 400, 140), { low: 0, high: 0 })
})

test('missing rates give no share', () => {
  assert.equal(humanShare(null, 'core', 200, 50), null)
  assert.equal(humanShare(FAKE, 'enhanced', 200, 50), null)
})

test('shares are put into whole numbers out of 100', () => {
  assert.deepEqual(shareInWords({ low: 0.3, high: 1 }), { filled: 0, outlined: 1, phrase: 'up to 1' })
  assert.deepEqual(shareInWords({ low: 0.6, high: 1.4 }), { filled: 1, outlined: 0, phrase: 'about 1' })
  assert.deepEqual(shareInWords({ low: 2.7, high: 5.2 }), { filled: 3, outlined: 2, phrase: '3 to 5' })
  assert.deepEqual(shareInWords({ low: 0.1, high: 0.4 }), { filled: 0, outlined: 0, phrase: 'fewer than 1' })
})

test('shipped human rates are complete and never rise with the score', () => {
  const rates: HumanRates = JSON.parse(readFileSync(new URL('../public/model/human_rates.json', import.meta.url), 'utf8'))
  for (const engine of ['core', 'enhanced'] as const) {
    assert.ok(rates[engine].length > 0)
    for (const bucket of rates[engine]) {
      for (const p of [bucket.familiar, bucket.outside]) {
        assert.equal(p.perMille.length, 101)
        assert.equal(p.perMille[0], 1000)
        assert.ok(p.perMille.every((v, i) => i === 0 || v <= p.perMille[i - 1]))
        assert.ok(p.n >= 100, 'each pool should rest on at least 100 human texts')
      }
    }
  }
})
