#!/usr/bin/env python3
"""Check view changes and resets against decoded Chrome frames and live API state."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from playwright.async_api import async_playwright


async def displayed(page):
    return await page.evaluate("""() => {
        const read = s => document.querySelector(s)?.textContent?.trim();
        const img = document.querySelector('#camera-slot img');
        return {
            url: img?.complete && img.naturalWidth > 0 && img.src === img.currentSrc
                && !document.querySelector('#camera-slot').hidden ? img.currentSrc : null,
            tick: Number(read('#hud-tick')?.replace('Tick ', '')),
            selected_view: document.querySelector('#view-group [aria-pressed=true]')?.dataset.view,
            selected_scenario: document.querySelector('#scenario-group [aria-pressed=true]')?.dataset.scenario,
            paused: document.querySelector('#btn-pause')?.getAttribute('aria-pressed') === 'true',
            banner: document.querySelector('#stage-banner').hidden ? '' : read('#stage-banner-text'),
            feedback: read('#feedback-line'),
        };
    }""")


def image_key(url):
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)
    return parsed.path.rsplit('/', 1)[0], query['run_id'][0], int(query['sequence'][0])


async def get_json(page, url):
    response = await page.request.get(url, timeout=5000)
    if not response.ok:
        raise AssertionError(f'GET {urlsplit(url).path}: HTTP {response.status}')
    return await response.json()


async def matches(page, origin, path, state, view, run_id):
    if not state['url'] or state['selected_view'] != view:
        return False
    frame_path, frame_run, sequence = image_key(state['url'])
    if frame_path != path or frame_run != run_id:
        return False
    trace = await get_json(page, f'{origin}{path}/trace?run_id={run_id}')
    frame = next((entry for entry in trace['observations']
                  if entry['device'] == 'camera' and entry['sequence'] == sequence), None)
    if frame is None or frame['view'] != view or trace['run_id'] != run_id:
        return False
    ego_pixels = frame.get('actor_visible_pixels', {}).get('2', 0)
    return ego_pixels == 0 if view == 'cockpit' else ego_pixels > 100


async def wait_for_state(page, label, check, timeout=12):
    until = monotonic() + timeout
    while monotonic() < until:
        state = await displayed(page)
        if await check(state):
            return state
        await asyncio.sleep(0.12)
    raise AssertionError(f'{label}: {await displayed(page)}')


class WithheldAck:
    def __init__(self, *, drop=False):
        self.committed = asyncio.Event()
        self.release = asyncio.Event()
        self.drop = drop
        self.calls = []

    async def intercept(self, route):
        first = not self.calls
        entry = {'payload': route.request.post_data_json}
        self.calls.append(entry)
        response = await route.fetch()
        body = await response.json()
        entry.update(status=response.status, run_id=body.get('run_id'), tick=body.get('tick'), error=body.get('error'))
        if first:
            self.committed.set()
            await self.release.wait()
            if self.drop:
                return await route.abort('failed')
        return await route.fulfill(response=response)


async def run_case(browser, origin, name):
    context = await browser.new_context(viewport={'width': 1280, 'height': 900})
    page = await context.new_page()
    ack = WithheldAck(drop=name == 'paused_view_dropped_advance')
    result = {'case': name, 'passed': False, 'requests': ack.calls}
    session_path = None
    try:
        await page.goto(origin + "/drive.html")
        await page.wait_for_function("document.querySelector('#camera-slot img')?.naturalWidth > 0")
        await page.locator('#btn-start-task').click()
        await page.locator('#start-without-recording').click()
        await page.locator('#btn-pause').click()
        initial = await displayed(page)
        session_path, original_run, _ = image_key(initial['url'])
        snapshot = await get_json(page, origin + session_path)
        assert snapshot['run_id'] == original_run and initial['paused']

        async def shows(view, state):
            return state['paused'] and await matches(page, origin, session_path, state, view, original_run)

        result['default_cockpit'] = await wait_for_state(page, 'default cockpit', lambda state: shows('cockpit', state))
        await page.locator('[data-view="chase"]').click()
        initial = await wait_for_state(page, 'chase baseline', lambda state: shows('chase', state))
        snapshot = await get_json(page, origin + session_path)
        initial_tick = snapshot['tick']
        result['initial'] = {'run_id': original_run, 'tick': initial_tick, 'dom': initial}

        action = 'advance' if ack.drop else 'reset'
        await page.route(f'**{session_path}/{action}', ack.intercept)
        if not ack.drop:
            await page.locator("#scenario-menu summary").click()
        first_target = '[data-view="cockpit"]' if ack.drop else '[data-scenario="collision"]'
        await page.locator(first_target).click()
        await asyncio.wait_for(ack.committed.wait(), 10)
        first = ack.calls[0]
        assert first['status'] == 200 and first['run_id']
        if ack.drop:
            assert first['tick'] > initial_tick and first['run_id'] == original_run
            scenario, view = 'straight', 'cockpit'
        elif name == 'view_selected_during_reset':
            await page.locator('[data-view="cockpit"]').click()
            scenario, view = 'collision', 'cockpit'
        else:
            await page.locator("#scenario-menu summary").click()
            await page.locator('[data-scenario="straight"]').click()
            scenario, view = 'straight', 'chase'
        ack.release.set()

        async def expected(state):
            if not state['paused'] or state['selected_scenario'] != scenario or state['selected_view'] != view:
                return False
            latest = await get_json(page, origin + session_path)
            run = latest['run_id']
            if latest['scenario'] != scenario or latest['view'] != view or not latest['status']['ready']:
                return False
            if (ack.drop and run != original_run
                    or name == 'view_selected_during_reset' and run != first['run_id']
                    or name == 'consecutive_reset' and run in {original_run, first['run_id']}):
                return False
            return await matches(page, origin, session_path, state, view, run)

        shown = await wait_for_state(page, f'{scenario}/{view} displayed while paused', expected)
        await asyncio.sleep(0.3)
        end = await get_json(page, origin + session_path)
        assert shown['paused'] and end['tick'] == shown['tick'], 'simulation kept advancing during pause'
        result['passed'] = True
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    finally:
        ack.release.set()
        try:
            result['dom'] = await displayed(page)
            if session_path:
                snapshot = await get_json(page, origin + session_path)
                result['authority'] = {key: snapshot[key] for key in ('run_id', 'view', 'scenario', 'tick')}
                result['latest_observation_view'] = (snapshot['observations']['camera'] or {}).get('view')
        except Exception as error:
            result['capture_error'] = f'{type(error).__name__}: {error}'
        await page.close()
        if session_path:
            for attempt in range(5):
                response = await context.request.delete(origin + session_path, timeout=5000)
                if response.status != 409 or attempt == 4:
                    break
                await asyncio.sleep(0.15)
            result['cleanup_status'] = response.status
        await context.close()
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8927')
    parser.add_argument('--out', type=Path, default=Path('.artifacts/acceptance/view-reset-races.json'))
    args = parser.parse_args()
    async with async_playwright() as playwright:
        async with await playwright.chromium.launch(channel='chrome', args=['--disable-dev-shm-usage']) as browser:
            cases = [await run_case(browser, args.url.rstrip('/'), name) for name in (
                'paused_view_dropped_advance', 'view_selected_during_reset', 'consecutive_reset')]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + '\n', encoding="utf-8")
    for case in cases:
        print(case['case'], 'PASS' if case['passed'] else 'FAIL', case.get('error', ''))
    return 0 if all(case['passed'] for case in cases) else 1


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
