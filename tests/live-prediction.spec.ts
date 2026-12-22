import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

const paracetamol = {
  success: true,
  measurements: [{ name: 'p-Hydroxyacetanilide', logS: -1.03, line: 917, split: 'training' }],
  measurementSource: 'https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv',
  smiles: 'CC(=O)Nc1ccc(O)cc1',
  canonicalSmiles: 'CC(=O)Nc1ccc(O)cc1',
  predictions: { view1: -1.887, view2: -1.02, view3: -1.379, fused: -1.616 },
  gates: [0.0049, 0.0015, 0.9937],
  metrics: { atoms: 11, rings: 1, mass: 151.16, logP: 1.35 },
  modelSource: 'TriBioNode v2 ONNX 059c10908ae7',
}

for (const width of [390, 768, 1440]) {
  test(`live predictions and routing weights at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 950 })
    await page.route('**/api/predict', route => route.fulfill({ json: paracetamol }))
    await page.goto('/')
    await page.getByRole('button', { name: 'Paracetamol', exact: true }).click()
    const summary = page.getByRole('region', { name: 'Live prediction summary' })
    await expect(summary.getByText('-1.616', { exact: true })).toBeVisible()
    await expect(summary).toContainText('3.66 mg/mL')
    await expect(summary).toContainText('14.11 mg/mL')
    await expect(summary).toContainText('10.45 mg/mL')
    await expect(summary).toContainText('0.586')
    await expect(summary).toContainText('Reconstructed ESOL split · training')
    await expect(summary.getByRole('link')).toHaveAttribute('href', paracetamol.measurementSource + '#L917')
    await expect(page.locator('.live-results-shell .prediction-plot')).toContainText('Experimental -1.03')
    const rows = summary.getByRole('table').locator('tbody tr')
    await expect(rows).toHaveCount(3)
    for (const [i, [name, value, error, weight]] of [
      ['1D Sequence', '-1.887', '0.857', '0.49%'],
      ['2D Graph', '-1.020', '0.010', '0.15%'],
      ['3D Geometry', '-1.379', '0.349', '99.37%'],
    ].entries()) {
      await expect(rows.nth(i).getByRole('rowheader')).toContainText(name)
      await expect(rows.nth(i).getByRole('cell')).toHaveText([value, error, weight])
    }
    expect(await summary.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    const pending = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Export JSON' }).click()
    const output = JSON.parse(await readFile(await (await pending).path(), 'utf8'))
    expect(output.predictions).toEqual(paracetamol.predictions)
    expect(Object.values(output.gatingWeights)).toEqual(paracetamol.gates)
    expect(output.experimental).toBe(-1.03)
    expect(output.absoluteErrors).toEqual({ view1: 0.857, view2: 0.01, view3: 0.349, fused: 0.586 })
    expect(output.measurements).toEqual(paracetamol.measurements)
  })
}

test('selecting a second reference updates errors, then an unknown molecule clears them', async ({ page }) => {
  const records = [
    { name: 'mannitol', logS: 0.06, line: 235, split: 'training' },
    { name: 'Sorbitol', logS: 1.09, line: 278, split: 'training' },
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
  await expect(panel).toContainText('1.676')
  await panel.getByRole('combobox').selectOption('278')
  await expect(panel).toContainText('2.706')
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
