import unittest
from agent_context import Context, budgets, Budget, NeedInput, NAV, HVAC, COM, LIGHT

TEMP, START = 'climate-temperature', 'navigation-start'


class Isolation(unittest.TestCase):
    def setUp(self):
        self.c = Context(budgets())

    def test_domains(self):
        self.c.begin('导航去公园，主副驾调到22度。', [START, TEMP])
        self.c.remember(NAV, START, 'private')
        self.c.remember(HVAC, TEMP, 'temp')
        self.assertNotIn('private', str(self.c.view(HVAC)))
        self.assertNotIn('公园', str(self.c.view(HVAC)))
        self.assertNotIn('22度', str(self.c.view(NAV)))
        self.c.begin('风量调到3档', ['climate-fan-speed'])
        self.assertEqual([], self.c.view(HVAC)['相关记录'])
        self.c.begin('开始导航', [START])
        self.assertIn('private', str(self.c.view(NAV)))
        self.assertNotIn('private', str(Context(budgets()).history))

    def test_scope(self):
        self.c.begin('导航后打电话', [START, 'place-phone-call'])
        self.c.publish(NAV, 'navigation_started', True)
        self.assertTrue(self.c.require(COM, 'navigation_started'))
        with self.assertRaises(ValueError):
            self.c.require(NAV, 'navigation_started')
        self.c.begin('打电话', ['place-phone-call'])
        with self.assertRaises(NeedInput):
            self.c.require(COM, 'navigation_started')

    def test_required_survives(self):
        self.c.begin('确认开启', ['exterior-lights-control'])
        self.c.publish(LIGHT, 'fog_pending', True)
        self.c.remember(LIGHT, 'exterior-lights-control', 'extra')
        self.c.begin('开启雾灯', ['exterior-lights-control'])
        self.assertTrue(self.c.require(LIGHT, 'fog_pending'))
        self.assertNotIn('extra', str(self.c.view(LIGHT)))
        self.assertIn('fog_pending', str(self.c.view(LIGHT)))
        self.c.limits[LIGHT] = Budget(0, 0, 2)
        with self.assertRaises(NeedInput):
            self.c.render('SYSTEM_BLOCK USER_BLOCK', LIGHT, 'system', 'question')

    def test_unrelated_history_does_not_change_prompt(self):
        def build(shared, item):
            c = Context(budgets(), shared=shared)
            c.begin('查一下温度', [TEMP])
            c.remember(HVAC, TEMP, item)
            c.begin('导航去公园，查看通讯录号码。', [START, 'contacts-lookup'])
            return c.render('SYSTEM_BLOCK USER_BLOCK', NAV, 'sys', 'route')
        self.assertEqual(build(False, '22'), build(False, '26'))
        self.assertNotEqual(build(True, '22'), build(True, '26'))
        self.assertNotIn('通讯录', build(False, '22'))

    def test_event_handoff_expires_and_rejects_wrong_sender(self):
        c = self.c
        c.begin('去今天日程的地点', ['calendar-read', START])
        with self.assertRaises(ValueError):
            c.publish(NAV, 'event_location', 'forged')
        c.publish(COM, 'event_location', 'park')
        c.publish(COM, 'attendees', ['person'])
        self.assertEqual(c.require(NAV, 'event_location'), 'park')
        self.assertNotIn('person', str(c.view(NAV)))
        c.begin('去今天日程的地点', ['calendar-read', START])
        with self.assertRaises(NeedInput):
            c.require(NAV, 'event_location')
        self.assertEqual(c.require(COM, 'attendees'), ['person'])
        c.begin('读日程', ['calendar-read'])
        with self.assertRaises(NeedInput):
            c.require(COM, 'attendees')

    def test_zero_history_and_prompt_limit(self):
        c = self.c
        c.limits[NAV] = Budget(0, 0, 150)
        c.begin('导航去公园', [START])
        c.remember(NAV, START, 'x' * 100)
        self.assertEqual(c.view(NAV)['相关记录'], [])
        with self.assertRaises(ValueError):
            Budget(2, -1, 1024)
        c.limits[NAV] = Budget(1, 999, 60)
        c.remember(NAV, START, '长记录' * 100)
        p = c.render('SYSTEM_BLOCK USER_BLOCK', NAV, 'sys', 'task')
        self.assertNotIn('长记录', p)
        self.assertIn('导航去公园', p)

    def test_failed_navigation_cannot_dial(self):
        from cockpit_actions import Actions
        from types import SimpleNamespace
        c = self.c
        c.begin('查王萍号码', ['contacts-lookup'])
        c.publish(COM, 'contact', ['王萍', 'SIM-003'])
        c.begin('启动后拨打王萍', ['place-phone-call'])
        calls = []
        action = Actions(c, SimpleNamespace(place=None, labels={}), lambda *a: calls.append(a),
                         None, '2026-12-17T17:20')
        with self.assertRaises(NeedInput):
            action.run(['place-phone-call'])
        self.assertFalse(calls)


if __name__ == '__main__':
    unittest.main()
