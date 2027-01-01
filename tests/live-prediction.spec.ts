import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

import paracetamol from './unified-result.json' with { type: 'json' }

for (const width of [390, 768, 1440]) {
  test(`live predictions and routing weights at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 950 })
    await page.route('**/api/predict', route => route.fulfill({ json: paracetamol }))
    await page.goto('/')
    await page.getByRole('button', { name: 'Paracetamol', exact: true }).click()
    const summary = page.getByRole('region', { name: 'Live prediction summary' })
    await expect(summary.getByText('-1.171', { exact: true })).toBeVisible()
    await expect(summary).toContainText('10.20 mg/mL')
    await expect(summary).toContainText('14.11 mg/mL')
    await expect(summary).toContainText('3.91 mg/mL')
    await expect(summary).toContainText('0.141')
    await expect(summary).toContainText('may include training data')
    await expect(summary.getByRole('link')).toHaveAttribute('href', paracetamol.measurementSource + '#L917')
    await expect(page.locator('.live-results-shell .prediction-plot')).toHaveCount(0)
    await page.getByText('All 88 model outputs').click()
    await page.getByText('Continuous predictions', { exact: true }).click()
    await expect(page.locator('.unified-endpoints tbody tr')).toHaveCount(88)
    await expect(page.getByText('ESOL_measured_logS', { exact: true })).toBeVisible()
    await expect(page.getByText('Experimental', { exact: true }).first()).toBeAttached()
    const rows = summary.getByRole('table').locator('tbody tr')
    await expect(rows).toHaveCount(3)
    for (const [i, [name, weight]] of [
      ['1D Sequence', '93.53%'], ['2D Graph', '1.27%'], ['3D Geometry', '5.20%'],
    ].entries()) {
      await expect(rows.nth(i).getByRole('rowheader')).toContainText(name)
      await expect(rows.nth(i).getByRole('cell')).toHaveText(weight)
    }
    expect(await summary.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    const pending = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Export JSON' }).click()
    const output = JSON.parse(await readFile(await (await pending).path(), 'utf8'))
    expect(output.predictions).toEqual(paracetamol.predictions)
    expect(Object.values(output.gatingWeights)).toEqual(paracetamol.gates)
    expect(output.experimental).toBe(-1.03)
    expect(output.absoluteErrors.fused).toBeCloseTo(0.140807, 5)
    expect(output.endpoints).toEqual(paracetamol.endpoints)
    expect(output.measurements).toEqual(paracetamol.measurements)
  })
}

test('selecting a second reference updates errors, then an unknown molecule clears them', async ({ page }) => {
  const records = [
    { name: 'mannitol', logS: 0.06, line: 235 },
    { name: 'Sorbitol', logS: 1.09, line: 278 },
  ]
  const smiles = 'OCC(O)C(O)C(O)C(O)CO'
  await page.route('https://pubchem.ncbi.nlm.nih.gov/**', route => route.fulfill({ json: {} }))
  await page.route('**/api/predict', route => {
    const input = route.request().postDataJSON().smiles
    return route.fulfill({ json: {
      ...paracetamol, smiles: input, canonicalSmiles: input,
      measurements: input === smiles ? records : [],
    } })
  })
  await page.goto('/')
  await page.locator('.live-smiles-input').fill(smiles)
  await page.getByRole('button', { name: 'Predict', exact: true }).click()
  const panel = page.getByRole('region', { name: 'Live prediction summary' })
  await expect(panel).toContainText('1.231')
  await panel.getByRole('combobox').selectOption('278')
  await expect(panel).toContainText('2.261')
  await expect(page.locator('.architecture-prediction')).toContainText('Experimental 1.090')
  await page.getByRole('button', { name: 'Aspirin', exact: true }).click()
  await expect(panel).toContainText('Experimental solubility unavailable')
  await expect(panel.getByText('Abs. error')).toHaveCount(0)
  await expect(page.locator('.architecture-prediction')).toContainText('Experimental unavailable')
  const pending = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export JSON' }).click()
  const output = JSON.parse(await readFile(await (await pending).path(), 'utf8'))
  expect(output.experimental).toBeNull()
  expect(output.absoluteErrors).toBeNull()
})
