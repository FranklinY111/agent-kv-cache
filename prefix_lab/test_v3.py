import unittest

from v3_agents import (Memory, FAN, LIGHT, ROUTER, CHAT, MEMORY, SLOT, SYSTEM,
                       action, catalog, parse_command, preference, Mode, Session)
from context_run import City


class ProtocolTest(unittest.TestCase):
    def test_windows_input(self):
        from v3_run import console_text
        self.assertEqual(preference(console_text('\ufeff记住我的风量偏好为3档 ')), (FAN,'3','风量3'))

    def test_catalog(self):
        self.assertNotIn('set_ambient_lights', catalog(FAN))
        self.assertNotIn('set_fan_speed', catalog(LIGHT))
        self.assertNotIn('set_', SYSTEM[ROUTER])
        self.assertEqual(len(SLOT), len(set(SLOT.values())))

    def test_permissions(self):
        for text in ['不要把风量调到3档', '风量调到6档', '假如风量设为4档',
                     '氛围灯改成蓝色，别动风量', '风量调到1档，风量调到2档',
                     '记住我的风量偏好为3档', '把风量调到2档后打开车窗']:
            self.assertFalse(parse_command(text))
        self.assertIsNone(preference('风量调到2档'))
        self.assertIsNone(preference('别记住我的风量偏好为2档'))
        self.assertEqual(action(LIGHT, '绿')['kwargs'], dict(on=True, lightcolor='GREEN'))
        with self.assertRaises(ValueError):
            action(FAN, '6')

    def test_edit(self):
        m = Memory()
        self.assertEqual(m.edit(preference('记住我的风量偏好为3档'), '风量3', 1), 'updated')
        m.edit(preference('记住我的氛围灯偏好为蓝色'), '灯色蓝', 2)
        jobs = parse_command('把风量调到偏好档位，氛围灯设为偏好颜色')
        self.assertEqual(m.required(FAN, jobs[FAN], 'demand'), '3')
        self.assertIsNone(m.required(FAN, jobs[FAN], 'no_read'))
        self.assertFalse(m.view(FAN, None, 'demand'))
        self.assertNotIn('蓝', str(m.view(FAN, '偏好', 'demand')))
        self.assertEqual(m.edit(preference('更新风量偏好为2档'), '无', 3), 'clarify')
        self.assertNotIn(FAN, m.prefs)
        self.assertEqual(m.edit(preference('忘记我的氛围灯偏好'), '无', 4), 'deleted')
        self.assertFalse(m.prefs)
        self.assertFalse(Memory().prefs)

    def test_commit(self):
        # Stub only in tests; Episode executes the actual Beijing tools.
        class Fake:
            def erase(self, i):
                pass
        s = Session(Fake(), None, City.load(), Mode(parallel=False), 'unused')
        outputs = {ROUTER: '双域', MEMORY: '无', FAN: '4', LIGHT: '绿', CHAT: '你好'}
        s.infer = lambda role, *args: dict(role=role, text=outputs[role])
        cmd = '风量调到4档，氛围灯改成蓝色'
        self.assertFalse(s.run(cmd)['steps'])
        outputs[LIGHT] = '蓝'
        self.assertEqual(len(s.run(cmd)['steps']), 2)
        self.assertFalse(s.run('风量设为偏好档位，氛围灯改成蓝色')['steps'])
        self.assertEqual(len(s.run('风量设为上次档位，氛围灯改成蓝色')['steps']), 2)
        outputs[ROUTER] = CHAT
        self.assertFalse(s.run('风量调到4档')['steps'])
        self.assertEqual(s.run('你好')['status'], 'chat')
        self.assertEqual(s.run('不要操作风量')['status'], 'stop')


if __name__ == '__main__':
    unittest.main()
