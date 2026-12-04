// STUB — replaced by the progress-screen agent (contract: docs/LEARN_MODE.md, "progress.js").
// Full-screen overlay showing how the player is doing (from skill.summary()).

import { summary } from './skill.js';

export function openProgress() { console.log('progress', summary()); }
export function closeProgress() {}
