"""Constrained simulator actions. Inputs are scoped clauses, public clock and real receipts."""
import math
import re
from datetime import datetime

from agent_context import NAV, EV, COM, LIGHT, BODY, HVAC, NeedInput
from data import LINKS
from retrieve import D

START = 'navigation-start'
STATUS = 'get_current_navigation_state'
ROUTES = 'get_routes_from_start_to_destination'
TEMP = 'climate-temperature'
FAN = 'climate-fan-speed'
DEFROST = 'climate-window-defrost'
AC = 'climate-air-conditioning'
WIN = 'windows-open-and-position'
TRIP = 'ev-trip-plan'
RANGE = 'ev-range-feasibility'
POI = 'poi-search'
PRESET = {'vehicle_settings': {'climate_control': True}}
REAR = {'REAR_LEFT': 'DRIVER_REAR', 'REAR_RIGHT': 'PASSENGER_REAR'}
CHARGER = ['charging_stations::has_dc_plug', 'charging_stations::has_available_plug']


def ensure(condition, message):
    if not condition:
        raise NeedInput(message)


def number(text, unit):
    match = re.search(r'(\d+(?:\.\d+)?)\s*' + unit, text)
    ensure(match, '缺少数值 ' + unit)
    n = float(match[1])
    return int(n) if n.is_integer() else n


def first(items):
    ensure(items, '未找到候选项')
    return items[0]


class Actions:
    def __init__(self, context, router, execute, decide, clock):
        self.ctx = context
        self.places = router.place
        self.location_labels = router.labels
        self.execute = execute
        self.decide = decide
        self.now = datetime.fromisoformat(clock)

    def call(self, skill, name, **kwargs):
        role = D[skill]
        if skill not in self.ctx.skills.get(role, []) or name not in LINKS[skill]:
            raise ValueError((role, skill, name))
        result = self.execute(skill, name, kwargs)
        # Avoid geometry, contact records, mail contents and arbitrary text in history.
        fields = ('driver_c', 'passenger_c', 'fan_level', 'on', 'soc_pct', 'range_km',
                  'remaining_m', 'condition', 'navigation_active', 'windows', 'ac_on', 'seat_heat')
        self.ctx.remember(role, skill, [name, {k: result[k] for k in fields if k in result}])
        return result

    def pick(self, role, question, choices, parsed):
        ensure(parsed in choices, '指令不明确 ' + question)
        if self.decide is None:
            return parsed
        chosen = self.decide(self.ctx, role, question, choices)
        ensure(chosen == parsed, '选择与显式约束冲突 ' + question)
        return chosen

    def run(self, skills):
        ensure(skills, '未找到技能')
        parts = self.ctx.parts
        # Keep the router's skill order. One controller owns interleaved steps
        # (e.g. charger lookup between SOC and charging-time calculation).
        charging = TRIP in skills
        for role, selected in self.ctx.skills.items():
            text = parts[role]
            if role == NAV and not charging:
                self.navigation(selected, text)
            elif role == EV:
                self.energy(selected, text)
            elif role == COM:
                self.communication(selected, text)
            elif role == HVAC:
                self.climate(selected, text)
            elif role == BODY:
                self.body(selected, text)
            elif role == LIGHT:
                self.light(selected, text)

    def weather(self, skill, location='HERE', when=None):
        now = self.now
        hour, minute = map(int, when.split(':')) if when else (now.hour, now.minute)
        return self.call(skill, 'get_weather', location_or_poi_id=location, month=now.month,
                         day=now.day, time_hour_24hformat=hour, time_minutes=minute)

    def locate(self, skill, name):
        return self.call(skill, 'get_location_id_by_location_name', location=name)['id']

    def metric(self, role, text):
        key = first(re.findall('最快|最短', text))
        return self.pick(role, '路线偏好。', ['最快', '最短'], key)

    def route(self, skill, start, end, metric):
        rows = self.call(skill, ROUTES, start_id=start, destination_id=end)['routes']
        return min(rows, key=lambda x: x['duration_s' if metric == '最快' else 'distance_m'])

    def status(self, skill):
        return self.call(skill, STATUS, detailed_information=True)

    def start(self, routes):
        self.call(START, 'set_new_navigation', route_ids=routes)
        self.ctx.publish(NAV, 'navigation_started', True)

    def poi(self, text, center='HERE', along=None, charging=False):
        kinds = {'咖啡': 'coffee', '餐': 'restaurants', '停车': 'parking', '充电': 'charging_stations',
                 '直流': 'charging_stations'}
        category = 'charging_stations' if charging else first([v for k, v in kinds.items()
                                                              if k in self.places.sub('', text)])
        args = dict(category_poi=category, filters=['any::currently_open'] +
                    (CHARGER if category == 'charging_stations' else []))
        if along:
            rid = first(along['route_ids'])
            km = self.call(POI, 'convert_route_distance_and_time', route_id=rid,
                           time_minutes=number(text, '分钟'))['distance_km']
            return self.call(POI, 'search_poi_along_the_route', route_id=rid,
                             at_kilometer=round(km), **args)
        places = self.call(POI, 'search_poi_at_location', location_id=center, **args)['places']
        ensure(places, '附近无可用地点')
        return min(places, key=lambda x: x['distance_km'])

    def navigation(self, skills, text):
        skill = skills[0]
        names = self.places.findall(text)
        if skill == 'navigation-status':
            self.status(skill)
            return
        if skill == POI and START not in skills:
            self.poi(text, along=self.status(POI))
            return
        if START not in skills:
            self.edit_route(skills, text, names)
            return
        if skill == POI:
            stop = self.poi(text, self.locate(POI, first(names)))['id']
            options = self.call(START, ROUTES, start_id='HERE', destination_id=stop)['routes']
            self.ctx.publish(NAV, 'planned_routes', {
                key: [min(options, key=lambda x: x[field])['route_id']]
                for key, field in [('最快', 'duration_s'), ('最短', 'distance_m')]})
            return
        if 'contacts-lookup' in self.ctx.skills.get(COM, []):
            dest = self.locate(START, first(names))
            leg = self.route(START, 'HERE', dest, self.metric(NAV, text))
            self.ctx.publish(NAV, 'planned_routes', [leg['route_id']])
            return
        state = self.status(START)
        ensure(not state['navigation_active'], '已有导航')
        ensure(text and not re.search('不要|不启动|暂不|别导航|只查|先不', text), '未授权启动')
        if 'calendar-read' in self.ctx.skills.get(COM, []):
            targets = [self.ctx.require(NAV, 'event_location')]
        elif not names:
            key = 'charge_routes' if 'charge_routes' in self.ctx.facts else 'planned_routes'
            proposal = self.ctx.require(NAV, key)
            if isinstance(proposal, dict):
                proposal = proposal[self.metric(NAV, text)]
            self.start(proposal)
            return
        else:
            targets = [self.locate(START, n) for n in names]
        cond = 'navigation-conditional-by-weather'
        if cond in skills:
            ensure(len(targets) == 2, '天气分支需要两个目的地')
            raining = self.weather(cond)['condition'] == 'rain'
            targets = [targets[0 if raining else 1]]
        metric = self.metric(NAV, text)
        ids = [self.route(START, a, b, metric)['route_id'] for a, b in zip(['HERE'] + targets, targets)]
        self.start(ids)

    def edit_route(self, skills, text, names):
        for skill in skills:
            state = self.status(skill)
            points = state['waypoint_ids']
            ensure(state['navigation_active'] and len(points) >= 2, '缺少原路线')
            if skill == 'navigation-remove-destination':
                self.call(skill, 'navigation_delete_destination', destination_id_to_delete=points[-1])
                continue
            metric = self.metric(NAV, text)
            if skill == 'navigation-remove-waypoint':
                ensure(len(points) == 3, '需指定途经点')
                link = self.route(skill, points[0], points[-1], metric)
                self.call(skill, 'navigation_delete_waypoint', waypoint_id_to_delete=points[1],
                          route_id_without_waypoint=link['route_id'])
                continue
            replace = skill == 'navigation-replace-waypoint'
            dest = self.locate(skill, first(names[1:] if replace else names))
            start = points[0] if replace else points[-2]
            to = self.route(skill, start, dest, metric)['route_id']
            if skill == 'navigation-change-destination':
                self.call(skill, 'navigation_replace_final_destination',
                          new_destination_id=dest, route_id_leading_to_new_destination=to)
                continue
            away = self.route(skill, dest, points[-1], metric)['route_id']
            pair = dict(route_id_leading_to_new_waypoint=to, route_id_leading_away_from_new_waypoint=away)
            if replace:
                self.call(skill, 'navigation_replace_one_waypoint', waypoint_id_to_replace=points[1],
                          new_waypoint_id=dest, **pair)
            else:
                self.call(skill, 'navigation_add_one_waypoint', waypoint_id_to_add=dest,
                          waypoint_id_before_new_waypoint=start, waypoint_id_after_new_waypoint=points[-1], **pair)

    def energy(self, skills, text):
        if TRIP in skills and RANGE in skills:
            soc = self.ctx.require(EV, 'soc')
            station = self.poi('', charging=True)
            plug = self.plug(station, soc)
            self.call(RANGE, 'calculate_charging_time_by_soc', **plug, target_state_of_charge=number(text, '%'))
            self.call(TRIP, 'calculate_charging_soc_by_time', **plug, charging_time=number(text, '分钟'))
            return
        skill = skills[0]
        if skill == TRIP:
            self.status(skill)
        soc = self.call(skill, 'get_charging_specs_and_status')['soc_pct']
        self.ctx.publish(EV, 'soc', soc)
        names = self.places.findall(text)
        if skill == TRIP:
            station = self.poi('', charging=True)
            dest = self.locate(skill, first(names))
            metric = self.metric(EV, text)
            a = self.route(skill, 'HERE', station['id'], metric)
            b = self.route(skill, station['id'], dest, metric)
            km = self.call(skill, 'get_distance_by_soc', initial_state_of_charge=soc, final_state_of_charge=0)['range_km']
            ensure(km > 0 and km >= a['distance_km'], '无法到达充电站')
            arrival = math.floor(soc * (1 - a['distance_km'] / km))
            target, reserve = map(int, re.findall(r'(\d+)%', text))
            self.call(skill, 'calculate_charging_time_by_soc', **self.plug(station, arrival),
                      target_state_of_charge=target)
            available = self.call(skill, 'get_distance_by_soc', initial_state_of_charge=target,
                                  final_state_of_charge=reserve)['range_km']
            ensure(available >= b['distance_km'], '补能后余量不足')
            self.ctx.publish(EV, 'charge_routes', [a['route_id'], b['route_id']])
        elif '%' in text and re.search(r'\d+%', text):
            if names:
                dest = self.locate(skill, names[0])
                self.route(skill, 'HERE', dest, self.metric(EV, text))
            self.call(skill, 'get_distance_by_soc', initial_state_of_charge=soc,
                      final_state_of_charge=number(text, '%'))

    @staticmethod
    def plug(station, soc):
        p = first([p for p in station['plugs'] if p['type'] == 'DC' and p['available']])
        return dict(charging_station_id=station['id'], charging_station_plug_id=p['plug_id'],
                    start_state_of_charge=soc)

    def communication(self, skills, text):
        lookup, email = 'contacts-lookup', 'send-email'
        if 'place-phone-call' in skills:
            self.ctx.require(COM, 'navigation_started')
            who, phone = self.ctx.require(COM, 'contact')
            ensure(who in text and re.search('呼叫|拨|打|电话', text), '拨号对象不明确')
            self.call('place-phone-call', 'call_phone_by_number', phone_number=phone)
            return
        if email in skills and 'calendar-read' not in skills:
            address, content = self.ctx.require(COM, 'draft')
            ensure(re.search('发送|发出|发给|发出去|发了|发吧', text) and not re.search('不|别|暂缓', text), '未确认邮件')
            self.call(email, 'send_email', email_addresses=[address], content_message=content)
            return
        if 'calendar-read' in skills:
            events = self.call('calendar-read', 'get_entries_from_calendar', month=self.now.month, day=self.now.day)
            event = first([e for e in events['entries'] if e['start'] >= self.now.strftime('%H:%M')])
            self.ctx.publish(COM, 'attendees', event['attendees'])
            self.ctx.publish(COM, 'event_location', event['location_id'])
            if email not in skills:
                return
            venue = self.location_labels.get(event['location_id'])
            ensure(venue, '未知日程地点')
            loc = first(self.call(email, 'get_location_id_by_location_name', location=venue)['locations'])
            ensure(loc['id'] == event['location_id'], '地点与日历不符')
            weather = self.weather(email, loc['id'], event['start'])
        names = re.findall('王萍|陈晨', text)
        if not names and email not in skills:
            self.call(lookup, 'get_contact_information', contact_ids=self.ctx.require(COM, 'attendees'))
            return
        who = first(names)
        matches = self.call(lookup, 'get_contact_id_by_contact_name', contact_first_name=who[1:],
                            contact_last_name=who[0])['contacts']
        if len(matches) > 1:
            label = self.pick(COM, '要找哪位联系人？', ['同事', '家人'], first(re.findall('同事|家人', text)))
            matches = [x for x in matches if x['label'] == label]
        ensure(len(matches) == 1, '联系人不唯一')
        contact = first(self.call(lookup, 'get_contact_information', contact_ids=[matches[0]['contact_id']])['contacts'])
        if email not in skills:
            self.ctx.publish(COM, 'contact', [who, contact['phone']])
            return
        self.call(email, 'get_user_preferences', preference_categories={'productivity_and_communication': {'email': True}})
        content = (f"{event['title']}于{event['start']}在{loc['name']}举行，"
                   f"届时{weather['description']}，约{weather['temperature_c']}度。")
        self.ctx.publish(COM, 'draft', [contact['email'], content])

    def close_blockers(self, skill, state):
        windows = self.call(skill, 'get_vehicle_window_positions')['windows']
        for seat, level in windows.items():
            if level > 20:
                self.call(skill, 'open_close_window', window=REAR.get(seat, seat), percentage=0)
        threshold = 2 if skill == DEFROST else 1
        if state['fan_level'] < threshold:
            self.call(skill, 'set_fan_speed', level=threshold)

    def climate(self, skills, text):
        fan = lambda level: self.call(FAN, 'set_fan_speed', level=level)
        temp = lambda zone, val: self.call(TEMP, 'set_climate_temperature', seat_zone=zone, temperature=val)
        read = lambda: self.call(TEMP, 'get_temperature_inside_car')
        air = 'climate-air-circulation'
        flow = 'climate-airflow-direction'
        seat = 'climate-seat-heating'
        wheel = 'climate-steering-wheel-heating'
        if DEFROST in skills:
            state = self.call(DEFROST, 'get_climate_settings')
            on = not re.search('关|停|取消', text)
            if on:
                self.close_blockers(DEFROST, state)
                self.call(DEFROST, 'get_user_preferences', preference_categories=PRESET)
                self.call(DEFROST, 'set_fan_airflow_direction', direction='WINDSHIELD')
                self.call(DEFROST, 'set_air_conditioning', on=True)
            self.call(DEFROST, 'set_window_defrost', defrost_window='FRONT', on=on)
        if AC in skills:
            on = not re.search('关|停', text.replace('开关', ''))
            if on:
                self.close_blockers(AC, self.call(AC, 'get_climate_settings'))
            self.call(AC, 'set_air_conditioning', on=on)
            if not on:
                self.ctx.publish(HVAC, 'ac_off', True)
        if wheel in skills:
            levels = self.call(seat, 'get_seat_heating_level')['seat_heat']
            self.call(wheel, 'set_steering_wheel_heating', level=levels['DRIVER'])
            self.call(seat, 'set_seat_heating', seat_zone='PASSENGER', level=max(0, levels['PASSENGER'] - 1))
            return
        if seat in skills:
            values = re.findall(r'(\d+)档', text)
            ensure(len(values) == 2, '座椅档位不完整')
            for zone, level in zip(['DRIVER', 'PASSENGER'], values):
                self.call(seat, 'set_seat_heating', seat_zone=zone, level=int(level))
        if TEMP in skills and WIN in self.ctx.skills.get(BODY, []):
            read()
            self.call(FAN, 'get_climate_settings')
            return
        if TEMP in skills and FAN in skills and air in skills:
            pref = self.call(TEMP, 'get_user_preferences', preference_categories=PRESET)
            prefs = pref['preferences']['vehicle_settings']['climate_control']
            temp('DRIVER', prefs['driver_c'])
            fan(prefs['fan_level'])
            read()
        else:
            if FAN in skills and skills.index(FAN) < (skills.index(TEMP) if TEMP in skills else len(skills)):
                if AC not in skills:
                    fan(number(text, '档'))
            if TEMP in skills:
                if air in skills:
                    temp('DRIVER', read()['passenger_c'])
                else:
                    value = number(text, '度')
                    if value < 10:
                        ensure('副驾' in text and re.search('升|加|高|暖|上调|调高', text), '相对温度不明确')
                        temp('PASSENGER', read()['passenger_c'] + value)
                    else:
                        zone = '副驾' if flow in skills else '两侧'
                        chosen = self.pick(HVAC, '温度设给哪个区域？主副驾、前排或两个温区表示两侧。',
                                           ['两侧', '主驾', '副驾'], zone)
                        temp({'两侧': 'ALL_ZONES', '主驾': 'DRIVER', '副驾': 'PASSENGER'}[chosen], value)
                if FAN in skills and skills.index(FAN) > skills.index(TEMP):
                    fan(number(text, '档'))
                if AC in skills or (air not in skills and value < 10):
                    read()
        if flow in skills:
            direction = '_'.join(k for cue, k in [('前挡', 'WINDSHIELD'), ('脸', 'HEAD'), ('脚', 'FEET')] if cue in text)
            ensure(direction, '出风方向不明确')
            self.call(flow, 'set_fan_airflow_direction', direction=direction)
            if TEMP in skills:
                read()
        if air in skills:
            modes = {'外循环': 'FRESH_AIR', '内循环': 'RECIRCULATION', '自动循环': 'AUTO'}
            mode = self.pick(HVAC, '使用哪种循环？', list(modes), first([k for k in modes if k in text]))
            self.call(air, 'set_air_circulation', mode=modes[mode])

    def body(self, skills, text):
        trunk = 'trunk-door'
        if trunk in skills:
            if re.search('确认|确定|同意|可以|开吧', text) and 'trunk_pending' in self.ctx.facts:
                self.ctx.require(BODY, 'trunk_pending')
                self.call(trunk, 'open_close_trunk_door', action='OPEN')
            else:
                state = self.call(trunk, 'get_trunk_door_position')
                if not state['trunk_open']:
                    self.ctx.publish(BODY, 'trunk_pending', True)
            return
        if 'sunroof' in skills:
            percent = number(text, '%')
            if 'sunshade' in skills:
                self.call('sunroof', 'open_close_sunroof', percentage=0)
                self.call('sunshade', 'open_close_sunshade', percentage=percent)
            else:
                state = self.call('sunroof', 'get_sunroof_and_sunshade_position')
                if self.weather('sunroof')['condition'] == 'clear':
                    if state['sunshade'] < 100:
                        self.call('sunroof', 'open_close_sunshade', percentage=100)
                    self.call('sunroof', 'open_close_sunroof', percentage=percent)
            return
        climate = self.ctx.skills.get(HVAC, [])
        if TEMP in climate:
            self.call(WIN, 'get_vehicle_window_positions')
        elif AC in climate:
            self.ctx.require(BODY, 'ac_off')
            ensure(not self.call(WIN, 'get_climate_settings')['ac_on'], '空调仍开着')
            self.call(WIN, 'open_close_window', window='ALL', percentage=number(text, '%'))
            self.call(FAN, 'set_fan_speed', level=number(self.ctx.parts[HVAC], '档'))
        elif climate:
            self.call(WIN, 'open_close_window', window='ALL', percentage=0)
        elif re.search(r'\d+%', text):
            value = number(text, '%')
            ensure(self.ctx.require(BODY, 'window_target') == value, '开度与待确认值不符')
            side = self.pick(BODY, '关严左后窗还是右后窗？', ['左后', '右后'], first(re.findall('左后|右后', text)))
            self.call(WIN, 'open_close_window', window='DRIVER', percentage=value)
            self.call(WIN, 'open_close_window', window='DRIVER_REAR' if side == '左后' else 'PASSENGER_REAR', percentage=0)
        else:
            windows = self.call(WIN, 'get_vehicle_window_positions')['windows']
            self.call(WIN, 'get_climate_settings')
            self.ctx.publish(BODY, 'window_target', windows['PASSENGER'])

    def light(self, skills, text):
        for skill in skills:
            if skill == 'exterior-lights-control':
                if '近光' in text:
                    self.ctx.require(LIGHT, 'fog_pending')
                    self.call(skill, 'set_head_lights_low_beams', on=True)
                    self.call(skill, 'set_fog_lights', on=True)
                else:
                    weather = self.weather(skill)
                    state = self.call(skill, 'get_exterior_lights_status')
                    if weather['condition'] in ('fog', 'snow', 'rain') and not state['low_beam']:
                        self.ctx.publish(LIGHT, 'fog_pending', True)
            elif skill == 'ambient-light-color':
                colors = dict(zip('红绿蓝黄橙紫白', 'RED GREEN BLUE YELLOW ORANGE PURPLE WHITE'.split()))
                color = self.pick(LIGHT, '氛围灯要哪种颜色？', list(colors), first([c for c in colors if c in text]))
                self.call(skill, 'set_ambient_lights', on=True, lightcolor=colors[color])
            else:
                seats = self.call(skill, 'get_seats_occupancy')['seats']
                if re.search('空座|有人|坐了人|占用|没人|乘坐', text):
                    targets = seats.items()
                elif '副驾' in text:
                    targets = [('PASSENGER', True)]
                elif '主驾' in text:
                    targets = [('DRIVER', True)]
                else:
                    ensure('关' in text or '熄' in text, '阅读灯操作不明确')
                    targets = [('ALL', False)]
                for seat, on in targets:
                    self.call(skill, 'set_reading_light', position=REAR.get(seat, seat), on=on)
