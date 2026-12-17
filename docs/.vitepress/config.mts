import { defineConfig } from 'vitepress';
import { fileURLToPath } from 'node:url';
import { examples } from './run.mjs';

const DOCS = fileURLToPath(new URL('..', import.meta.url));
// Every build runs the uncached `python run` blocks first: one that raises fails the build.
const run = examples(DOCS, fileURLToPath(new URL('../..', import.meta.url)));
console.log(`examples: ${await run.warm()} run`);

export default defineConfig({
  title: 'qlay',
  description: 'qlay: quantum physics simulation in Python on a Rust core, for CPU and GPU.',
  base: '/qlay/',
  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: '/qlay/icon.svg' }]],
  srcExclude: ['contract.md', 'superpowers/**'],
  markdown: { math: true, config: run.plugin },
  themeConfig: {
    logo: '/icon.svg',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Get started', link: '/getting-started' },
    ],
    sidebar: [
      { text: 'Start', items: [{ text: 'Get started', link: '/getting-started' }] },
      {
        text: 'Guide',
        items: [
          ['Start here', 'start'], ['Parts and states', 'parts'], ['Noise', 'noise'],
          ['Pulses, sweeps and units', 'time'], ['What gets rejected, and big jobs', 'rejected'],
          ['Numbers about states', 'info'], ['Noise as a map', 'channel'], ['Watching a system', 'watch'],
          ['Light that comes out', 'optics'], ['Baths with memory', 'bath'], ['Drives that repeat', 'floquet'],
          ['Many identical spins', 'spins'], ['Pulse design and fits', 'control'],
          ['Coming from QuTiP', 'qutip'], ['A Bell test', 'bell'], ['A Peres-Mermin square', 'peres'],
        ].map(([text, p]) => ({ text, link: '/guide/' + p })),
      },
      { text: 'Reference', items: [{ text: 'Every name', link: '/reference' }] },
    ],
    search: { provider: 'local' },
  },
});
