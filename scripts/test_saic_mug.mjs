import assert from 'node:assert/strict';
import { artworkPlacement, wordmarkPlacement, MUG_BODY_HEIGHT, MUG_OUTER_RADIUS } from '../assets/js/saic-mug-geometry.mjs';

const closeTo = (actual, expected, message) => {
  assert.ok(Math.abs(actual - expected) < 1e-12, `${message}: expected ${expected}, got ${actual}`);
};

const defaultPlacement = artworkPlacement(86, 1);
closeTo(defaultPlacement.height, MUG_BODY_HEIGHT * 0.86, 'default print height');
closeTo(defaultPlacement.y, MUG_BODY_HEIGHT / 2, 'default vertical center');
closeTo((MUG_BODY_HEIGHT - defaultPlacement.height) / 2, MUG_BODY_HEIGHT * 0.07, 'default top and bottom margins');

for (const aspect of [0.6, 1, 2.37]) {
  const placement = artworkPlacement(73, aspect);
  const radius = MUG_OUTER_RADIUS + 0.004;
  closeTo(placement.height, MUG_BODY_HEIGHT * 0.73, `height at aspect ${aspect}`);
  closeTo(placement.width / placement.height, aspect, `image aspect at ${aspect}`);
  closeTo(placement.thetaLength * radius, placement.width, `arc length at aspect ${aspect}`);
  closeTo(placement.thetaStart, -placement.thetaLength / 2, `horizontal centering at aspect ${aspect}`);
  closeTo(placement.y, MUG_BODY_HEIGHT / 2, `vertical center at aspect ${aspect}`);
}

for (const percent of [15, 40, 85]) {
  const mark = wordmarkPlacement(percent, 1063 / 319);
  closeTo(mark.thetaLength / (2 * Math.PI), percent / 100, 'wordmark arc');
  closeTo(mark.width / mark.height, 1063 / 319, 'wordmark aspect');
  closeTo(mark.y - mark.height / 2, 0.02 * MUG_BODY_HEIGHT, 'fixed wordmark bottom');
}

console.log('SAIC mug placement checks passed');
