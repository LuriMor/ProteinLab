// Capture real local application views; no folding jobs or provider requests.
import { chromium } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
const base = process.env.PROTEINLAB_FRONTEND_URL || 'http://127.0.0.1:5174';
const output = new URL('../public/landing/', import.meta.url);
const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']});
const page = await browser.newPage({viewport:{width:1440,height:960},deviceScaleFactor:1});
page.on('pageerror', e => console.error(e.message));
const run = '18e743cf-897e-4019-824a-acaac9a2b1b7';
try {
  await page.goto(base+'/workspace/'+run+'?view=both');
  await page.getByLabel('Representation', {exact:true}).selectOption('cartoon');
  await page.getByLabel('Color', {exact:true}).selectOption('secondary-structure');
  await page.waitForTimeout(3500);
  await page.screenshot({path:new URL('visualization.png',output).pathname});
  await page.getByRole('tab',{name:'Comparison',exact:true}).click();
  await page.waitForTimeout(600);
  await page.screenshot({path:new URL('evaluation.png',output).pathname});
  const renders = await page.evaluate(async (run) => {
    const { createWorkspaceViewer } = await import('/src/ui/workspace-molstar.ts');
    const { previewModel } = await import('/src/ui/preview-model.ts');
    const get = async path => (await (await fetch(path)).json()).data;
    const { reference:r, comparison:c } = await get('/api/v1/runs/'+run+'/reference');
    const a = await get('/api/v1/runs/'+run+'/analysis');
    const host=document.createElement('div');
    host.style.cssText='position:fixed;inset:0;width:1024px;height:1024px;--canvas:#060909';
    const canvas=document.createElement('canvas'); host.append(canvas); document.body.append(host);
    const control=new AbortController();
    const viewer=await createWorkspaceViewer(host,canvas,()=>{},control.signal);
    const ref={sequence:r.sequence,format:r.format,structureText:r.structure_text,representation:'reference',residues:r.residues.map(x=>({...x,chain_id:r.chain_id})),atomicBonds:r.atomic_bonds,confidence:r.ca_plddt};
    const model={sequence:a.sequence,format:a.format,structureText:a.pdb,representation:a.representation,residues:a.residues,atomicBonds:a.atomic_bonds,hydrogenBonds:a.hydrogen_bonds};
    const visual={representation:'cartoon',coloring:'sequence'};
    await viewer.load(ref,visual,control.signal);
    const protein=await viewer.capturePNG(1024,1024);
    await viewer.loadScene([{layer:'proteinlab',model,visual:{representation:'cartoon',coloring:'secondary-structure'}},{layer:'reference',model:{...ref,superposition:c?.superposition},visual:{representation:'cartoon',coloring:'element'}}],control.signal);
    const overlay=await viewer.capturePNG(1024,1024);
    const p=await getPreview();
    async function getPreview(){return (await (await fetch('/api/v1/previews',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sequence:r.sequence,representation:'heavy_atom'})})).json()).data;}
    await viewer.load(previewModel(p),{representation:'ball-and-stick',coloring:'element'},control.signal,{previewOnly:true});
    const extended=await viewer.capturePNG(1024,512);
    viewer.dispose();host.remove();
    return {protein,overlay,extended,provider:r.provider,reference:r.id};
  },run);
  for(const key of ['protein','overlay','extended']) await writeFile(new URL(key+'.png',output),Buffer.from(renders[key].split(',')[1],'base64'));
  console.log(JSON.stringify({run,provider:renders.provider,reference:renders.reference}));
  // Open the existing immutable example in the actual composer.
  await page.goto(base+ (process.env.COMPOSER_PATH || '/workspace'));
  await page.getByRole('tab',{name:'Examples',exact:true}).click();
  const card=page.locator('.project-card').filter({hasText:'Villin headpiece'});
  await card.hover();
  await card.getByRole('button',{name:/Open in editor/}).click();
  await page.waitForTimeout(3000);
  await page.screenshot({path:new URL('sequence.png',output).pathname});
} finally {await browser.close();}
