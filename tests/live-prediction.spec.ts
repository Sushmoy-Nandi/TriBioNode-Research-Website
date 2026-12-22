import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

const paracetamol = {
  success: true,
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
    const rows = summary.getByRole('table').locator('tbody tr')
    await expect(rows).toHaveCount(3)
    for (const [i, [name, value, weight]] of [
      ['1D Sequence', '-1.887', '0.49%'],
      ['2D Graph', '-1.020', '0.15%'],
      ['3D Geometry', '-1.379', '99.37%'],
    ].entries()) {
      await expect(rows.nth(i).getByRole('rowheader')).toContainText(name)
      await expect(rows.nth(i).getByRole('cell')).toHaveText([value, weight])
    }
    expect(await summary.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    const pending = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Export JSON' }).click()
    const output = JSON.parse(await readFile(await (await pending).path(), 'utf8'))
    expect(output.predictions).toEqual(paracetamol.predictions)
    expect(Object.values(output.gatingWeights)).toEqual(paracetamol.gates)
    expect(output).not.toHaveProperty('experimental')
  })
}
