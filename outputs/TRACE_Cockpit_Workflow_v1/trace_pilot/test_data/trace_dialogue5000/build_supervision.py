"""Generate 1,000 executable multi-turn supervision trajectories from TRACE tools."""

import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('TRACE_WORKFLOW_DATA_DIR',str(HERE.parents[2] / 'dataset')))
DATA_DIR.mkdir(parents=True,exist_ok=True)
sys.path.insert(0, str(HERE.parent / 'trace_base50_v1'))
from build import (AC, ADD, AMBIENT, CALENDAR, CHANGE, CIRC, CONTACT, DEFROST, EMAIL,
                   ENDPOINT, FAN, FLOW, LIGHT, NAV, PHONE, POI, RANGE, READING, REMOVE,
                   REPLACE, ROOF, SEAT, SHADE, STATUS, TEMP, TRIP, TRUNK, WEATHER, WHEEL,
                   WINDOW, BASE_CONFIG, CHARGER_FILTERS, WINDOW_KEYS, Case, City,
                   OFFICIAL_BASE, STYLE_TEXT, EXPERIENCE_TEXT, best_dc, charge_minutes,
                   climate_preferences, email_preferences, eta_for, json_value, load_sources,
                   locate, lookup_contact, nav_state, navigation_goal, near, nearest,
                   pick_route, query_weather, read_calendar, replay, route, route_candidates,
                   route_text, set_navigation, start_named_trip)

SEED = 20261219
PLACES = ['国家会议中心东门', '鸟巢东门停车场', '奥森南门', '北辰会议酒店', '北辰咖啡',
          '北辰小馆', '北辰面包房', '北辰生活超市', '北辰便民药房', '奥体门诊部',
          '首都机场', '北京环球影城', '颐和园东宫门', '天安门广场', '故宫']
LOCAL = PLACES[:10]
ORIGINS = ['sim-origin', 'sim-stadium', 'sim-forest', 'sim-conference']
CRITERIA = {'fastest': '最快', 'shortest': '最短'}
WINDOW_LABELS = {'DRIVER': '主驾窗', 'PASSENGER': '副驾窗', 'REAR_LEFT': '左后窗', 'REAR_RIGHT': '右后窗'}
COLORS = {'ORANGE': '橙色', 'BLUE': '蓝色', 'GREEN': '绿色', 'RED': '红色', 'PURPLE': '紫色', 'YELLOW': '黄色', 'WHITE': '白色'}
AIRFLOW = {'HEAD': '吹脸', 'FEET': '吹脚', 'HEAD_FEET': '吹脸和脚', 'WINDSHIELD_FEET': '吹前挡和脚'}
LOOPS = {'FRESH_AIR': '外循环', 'RECIRCULATION': '内循环', 'AUTO': '自动循环'}


def begin(c, *requirements, confirmation=False):
    c.begin('。'.join(requirements) + '。', confirmation=confirmation)
    c.turn['user_requirements'] = list(requirements)


def end(c, goal, *facts, decision=None):
    requirements=c.turn['user_requirements']
    for action,result in zip(c.turn['calls'],c.turn['expected_results']):
        if action['name']!='get_routes_from_start_to_destination':
            continue
        routes=result['routes']
        for measure,word,rule in [('duration_s','最快','如果耗时相同，选距离更短的路线'),('distance_m','最短','如果距离相同，选耗时更短的路线')]:
            values=[item[measure] for item in routes]
            if values and values.count(min(values))>1 and any(word in text for text in requirements) and rule not in requirements:
                requirements.append(rule)
                c.turn['input']='。'.join(requirements)+'。'
    if any(call['name'] in {'set_new_navigation','navigation_add_one_waypoint','navigation_replace_one_waypoint','navigation_replace_final_destination','navigation_delete_waypoint','navigation_delete_destination'} for call in c.turn['calls']):
        nav=c.world.snapshot()['navigation']
        if any(route['toll'] for route in nav.get('routes',[])):
            facts=(*facts,'所选路线存在收费路段')
    c.turn['answer_facts'] = list(facts)
    c.end('。'.join(facts) + '。', goal, decision)


def read_temp(c, depends=()):
    return c.call(TEMP, 'get_temperature_inside_car', depends=depends)


def set_temp(c, zone, value, depends=()):
    return c.call(TEMP, 'set_climate_temperature', depends=depends, seat_zone=zone, temperature=value)


def set_fan(c, level, depends=()):
    return c.call(FAN, 'set_fan_speed', depends=depends, level=level)


def get_random_temp(rng):
    return rng.choice([19, 19.5, 20, 20.5, 21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25, 25.5, 26])


def random_windows(rng):
    return {key: rng.choice([0, 5, 10, 15, 20, 30, 40, 50]) for key in WINDOW_KEYS}


def ac_cascade(c, skill=AC, *, defrost=False):
    climate = c.call(skill, 'get_climate_settings')
    windows = c.call(skill, 'get_vehicle_window_positions')
    closed = [c.call(skill, 'open_close_window', depends=(windows,), window=WINDOW_KEYS[key], percentage=0)
              for key, value in windows.result['windows'].items() if value > 20]
    minimum = 2 if defrost else 1
    fan = c.call(skill, 'set_fan_speed', depends=(climate,), level=minimum) if climate.result['fan_level'] < minimum else None
    prefs = climate_preferences(c, DEFROST, climate_control=True) if defrost else None
    flow = c.call(skill, 'set_fan_airflow_direction', depends=(climate,prefs), direction='WINDSHIELD') if defrost else None
    deps = (climate, windows, *closed, *((fan,) if fan else ()), *((flow,) if flow else ()))
    ac = c.call(skill, 'set_air_conditioning', depends=deps, on=True)
    if defrost:
        c.call(DEFROST, 'set_window_defrost', depends=(ac, *deps), defrost_window='FRONT', on=True)
    closed_names = '、'.join(WINDOW_LABELS[key] for key, value in windows.result['windows'].items() if value > 20)
    return closed_names, max(minimum, climate.result['fan_level'])


def climate_start(make, rng):
    c = make(ac_on=False, fan_level=rng.randrange(0, 4), windows=random_windows(rng))
    target, fan = get_random_temp(rng), rng.randint(1, 5)
    begin(c, '打开AC', f'主驾和副驾都设为{target:g}度')
    closed, level = ac_cascade(c)
    temp = set_temp(c, 'ALL_ZONES', target)
    read_temp(c, (temp,))
    end(c, {'ac_on': True, 'driver_c': target, 'passenger_c': target}, 'AC已打开', f'主副驾均为{target:g}度', f'风量{level}档', (f'{closed}已关闭' if closed else '侧窗开度符合空调要求'))
    begin(c, f'风量改为{fan}档', '切到外循环')
    set_fan(c, fan)
    c.call(CIRC, 'set_air_circulation', mode='FRESH_AIR')
    end(c, {'fan_level': fan, 'circulation': 'FRESH_AIR'}, f'风量{fan}档', '外循环已开启')
    return c


def defrost_trip(make, rng):
    c = make(ac_on=False, fan_level=rng.randint(0, 2), windows=random_windows(rng))
    fan, temp = rng.randint(1, 3), get_random_temp(rng)
    begin(c, '前挡玻璃起雾，打开前挡除雾', '按需要处理风机和车窗')
    closed, level = ac_cascade(c, DEFROST, defrost=True)
    end(c, {'defrost': {'FRONT': True}, 'ac_on': True, 'airflow': 'WINDSHIELD'}, '前挡除雾已开启', f'风量{level}档', 'AC已打开', (f'{closed}已关闭' if closed else '车窗开度符合要求'))
    begin(c, '关掉前挡除雾', f'风量调到{fan}档', f'两边温度都设为{temp:g}度')
    prior = c.call(DEFROST, 'get_climate_settings')
    c.call(DEFROST, 'set_window_defrost', depends=(prior,), defrost_window='FRONT', on=False)
    set_fan(c, fan)
    set_temp(c, 'ALL_ZONES', temp)
    end(c, {'defrost': {'FRONT': False}, 'fan_level': fan, 'driver_c': temp, 'passenger_c': temp}, '前挡除雾已关闭', f'风量{fan}档', f'两侧{temp:g}度')
    return c


def sync_temperature(make, rng):
    d, p = rng.choice([20, 21, 22, 23]), rng.choice([19, 20, 21, 22])
    c = make(driver_c=d, passenger_c=p)
    delta = rng.choice([1, 1.5, 2, 2.5, 3]); fan = rng.randint(1, 5)
    begin(c, f'副驾温度升高{delta:g}度', '主驾温度先保持', f'风量设为{fan}档')
    old = read_temp(c); target = old.result['passenger_c'] + delta
    change=set_temp(c, 'PASSENGER', target, (old,)); set_fan(c, fan); read_temp(c,(change,))
    warning=(f'两侧温差{abs(d-target):g}度，超过3度',) if abs(d-target)>3 else ()
    end(c, {'driver_c': d, 'passenger_c': target, 'fan_level': fan}, f'副驾{target:g}度', f'主驾保持{d:g}度', f'风量{fan}档',*warning)
    mode = rng.choice(list(LOOPS))
    begin(c, '主驾温度跟副驾同步', f'切换到{LOOPS[mode]}')
    current = read_temp(c); set_temp(c, 'DRIVER', current.result['passenger_c'], (current,))
    c.call(CIRC, 'set_air_circulation', mode=mode)
    end(c, {'driver_c': target, 'passenger_c': target, 'circulation': mode}, f'两侧均为{target:g}度', f'{LOOPS[mode]}已设置')
    return c


def airflow_windows(make, rng):
    c = make(ac_on=True, fan_level=rng.randint(1, 3), windows=random_windows(rng))
    opening, direction, fan = rng.choice([30, 35, 40, 45, 50, 60]), rng.choice(list(AIRFLOW)), rng.randint(1, 5)
    begin(c, '先关掉AC', f'四扇侧窗打开到{opening}%', f'风量调到{fan}档')
    ac = c.call(AC, 'set_air_conditioning', on=False)
    climate = c.call(WINDOW, 'get_climate_settings', depends=(ac,))
    c.call(WINDOW, 'open_close_window', depends=(climate,), window='ALL', percentage=opening)
    set_fan(c, fan)
    end(c, {'ac_on': False, 'windows': dict.fromkeys(WINDOW_KEYS, opening), 'fan_level': fan}, 'AC已关闭', f'四扇窗均为{opening}%', f'风量{fan}档')
    mode = rng.choice(list(LOOPS))
    begin(c, '四扇侧窗全部关严', f'出风方向改成{AIRFLOW[direction]}', f'设置{LOOPS[mode]}')
    c.call(WINDOW, 'open_close_window', window='ALL', percentage=0)
    c.call(FLOW, 'set_fan_airflow_direction', direction=direction)
    c.call(CIRC, 'set_air_circulation', mode=mode)
    end(c, {'windows': dict.fromkeys(WINDOW_KEYS, 0), 'airflow': direction, 'circulation': mode}, '四扇侧窗已关闭', f'出风{AIRFLOW[direction]}', f'{LOOPS[mode]}已设置')
    return c


def seat_wheel(make, rng):
    c = make(driver_c=get_random_temp(rng), passenger_c=get_random_temp(rng))
    driver, passenger, temp = rng.randint(1, 3), rng.randint(1, 3), get_random_temp(rng)
    begin(c, f'主驾座椅加热{driver}档', f'副驾座椅加热{passenger}档', f'两侧空调温度设为{temp:g}度')
    a = c.call(SEAT, 'set_seat_heating', seat_zone='DRIVER', level=driver)
    b = c.call(SEAT, 'set_seat_heating', seat_zone='PASSENGER', level=passenger)
    set_temp(c, 'ALL_ZONES', temp)
    end(c, {'seat_heat': {'DRIVER': driver, 'PASSENGER': passenger}, 'driver_c': temp, 'passenger_c': temp}, f'主驾座椅{driver}档', f'副驾座椅{passenger}档', f'两侧{temp:g}度')
    begin(c, '方向盘加热跟主驾座椅档位一样', '副驾座椅加热降低1档')
    levels = c.call(SEAT, 'get_seat_heating_level', depends=(a,b))
    c.call(WHEEL, 'set_steering_wheel_heating', depends=(levels,), level=levels.result['seat_heat']['DRIVER'])
    c.call(SEAT, 'set_seat_heating', depends=(levels,), seat_zone='PASSENGER', level=passenger-1)
    end(c, {'wheel_heat': driver, 'seat_heat': {'DRIVER': driver, 'PASSENGER': passenger-1}}, f'方向盘加热{driver}档', f'副驾座椅{passenger-1}档')
    return c


def preferred_climate(make, rng):
    c = make(driver_c=get_random_temp(rng), passenger_c=get_random_temp(rng), fan_level=rng.randint(0,5))
    mode, direction = rng.choice(list(LOOPS)), rng.choice(list(AIRFLOW))
    begin(c, '主驾温度和风量恢复常用设置', f'切换到{LOOPS[mode]}')
    pref = climate_preferences(c, TEMP, climate_control=True); values = pref.result['preferences']['vehicle_settings']['climate_control']
    setting=set_temp(c, 'DRIVER', values['driver_c'], (pref,)); set_fan(c, values['fan_level'], (pref,)); read=read_temp(c,(setting,))
    c.call(CIRC, 'set_air_circulation', mode=mode)
    gap=abs(read.result['driver_c']-read.result['passenger_c']); warning=(f'两侧温差{gap:g}度，超过3度',) if gap>3 else ()
    end(c, {'driver_c': values['driver_c'], 'fan_level': values['fan_level'], 'circulation': mode}, f'主驾{values["driver_c"]}度', f'风量{values["fan_level"]}档', f'{LOOPS[mode]}已设置',*warning)
    temp = get_random_temp(rng)
    begin(c, f'副驾温度改为{temp:g}度', f'出风方向设为{AIRFLOW[direction]}')
    setting=set_temp(c, 'PASSENGER', temp); c.call(FLOW, 'set_fan_airflow_direction', direction=direction); read=read_temp(c,(setting,))
    gap=abs(read.result['driver_c']-read.result['passenger_c']); warning=(f'两侧温差{gap:g}度，超过3度',) if gap>3 else ()
    end(c, {'passenger_c': temp, 'airflow': direction}, f'副驾{temp:g}度', f'出风{AIRFLOW[direction]}',*warning)
    return c


def window_sync(make, rng):
    left, right = rng.choice([30, 35, 40, 45, 50]), rng.choice([5, 10, 15, 20])
    c = make(ac_on=True, windows={'DRIVER':right, 'PASSENGER':left, 'REAR_LEFT':10, 'REAR_RIGHT':20})
    begin(c, '主驾窗开度调成和副驾窗一样', '先核查当前空调状态')
    w = c.call(WINDOW, 'get_vehicle_window_positions'); a = c.call(WINDOW, 'get_climate_settings')
    end(c, {'windows': {'DRIVER': right, 'PASSENGER': left}, 'ac_on': True}, f'副驾窗当前{left}%', 'AC正在运行，开窗会增加能耗', f'请确认主驾窗开到{left}%')
    rear = rng.choice(['REAR_LEFT','REAR_RIGHT'])
    begin(c, f'确认主驾窗开到{left}%', f'{WINDOW_LABELS[rear]}关严', confirmation=True)
    c.call(WINDOW, 'open_close_window', depends=(w,a), window='DRIVER', percentage=left)
    c.call(WINDOW, 'open_close_window', window=WINDOW_KEYS[rear], percentage=0)
    end(c, {'windows': {'DRIVER': left, rear:0}}, f'主驾窗已开到{left}%', f'{WINDOW_LABELS[rear]}已关闭')
    return c


def ambient_lights(make, rng):
    c = make(); color = rng.choice(list(COLORS)); second = rng.choice([x for x in COLORS if x != color])
    begin(c, f'氛围灯换成{COLORS[color]}', '所有阅读灯关掉')
    c.call(AMBIENT, 'set_ambient_lights', on=True, lightcolor=color)
    seats = c.call(READING, 'get_seats_occupancy'); c.call(READING, 'set_reading_light', depends=(seats,), position='ALL', on=False)
    end(c, {'ambient': {'on': True, 'color': color}, 'reading_lights':dict.fromkeys(WINDOW_KEYS,False)}, f'氛围灯{COLORS[color]}', '阅读灯已全关')
    begin(c, f'氛围灯改为{COLORS[second]}', '只打开有人坐的座位阅读灯，空座阅读灯关闭')
    c.call(AMBIENT, 'set_ambient_lights', on=True, lightcolor=second)
    seats = c.call(READING, 'get_seats_occupancy')
    for zone, occupied in seats.result['seats'].items():
        c.call(READING, 'set_reading_light', depends=(seats,), position=WINDOW_KEYS[zone], on=occupied)
    end(c, {'ambient':{'color':second}, 'reading_lights':seats.result['seats']}, f'氛围灯{COLORS[second]}', '主副驾阅读灯开启', '后排阅读灯关闭')
    return c


def roof_shade(make, rng):
    c = make(weather='clear', sunshade=rng.choice([0,10,20,30,50,70]))
    opening, ending = rng.choice([15,20,35,40,50,60]), rng.choice([0,10,20,30,40,50])
    begin(c, f'现在如果晴天就打开天窗到{opening}%', '需要先打开遮阳帘的话也一起处理')
    pos = c.call(ROOF,'get_sunroof_and_sunshade_position'); weather=query_weather(c,ROOF)
    shade=c.call(ROOF,'open_close_sunshade',depends=(pos,weather),percentage=100)
    c.call(ROOF,'open_close_sunroof',depends=(weather,shade),percentage=opening)
    end(c,{'sunroof':opening,'sunshade':100},'当前晴天','遮阳帘已全开',f'天窗{opening}%')
    begin(c,'关闭玻璃天窗',f'遮阳帘收至{ending}%')
    roof=c.call(ROOF,'open_close_sunroof',percentage=0); c.call(SHADE,'open_close_sunshade',depends=(roof,),percentage=ending)
    end(c,{'sunroof':0,'sunshade':ending},'天窗已关闭',f'遮阳帘{ending}%')
    return c


def trunk_lights(make,rng):
    c=make(); color=rng.choice(list(COLORS)); position=rng.choice(['DRIVER','PASSENGER']); label='主驾' if position=='DRIVER' else '副驾'; fan=rng.randint(1,5)
    begin(c,'车停稳了，帮我打开后备厢',f'{label}阅读灯开启',f'氛围灯设为{COLORS[color]}')
    seats=c.call(READING,'get_seats_occupancy'); c.call(READING,'set_reading_light',depends=(seats,),position=position,on=True)
    c.call(AMBIENT,'set_ambient_lights',on=True,lightcolor=color); trunk=c.call(TRUNK,'get_trunk_door_position')
    end(c,{'trunk_open':False,'reading_lights':{position:True},'ambient':{'color':color}},f'{label}阅读灯已开启',f'氛围灯{COLORS[color]}','确认打开后备厢吗？')
    begin(c,'确认打开后备厢', '所有阅读灯随后关闭',f'风量设成{fan}档',confirmation=True)
    c.call(TRUNK,'open_close_trunk_door',depends=(trunk,),action='OPEN'); seats=c.call(READING,'get_seats_occupancy'); c.call(READING,'set_reading_light',depends=(seats,),position='ALL',on=False)
    set_fan(c,fan)
    end(c,{'trunk_open':True,'reading_lights':dict.fromkeys(WINDOW_KEYS,False),'fan_level':fan},'后备厢已打开','所有阅读灯已关闭',f'风量{fan}档')
    return c


def fog_lights(make,rng):
    c=make(weather=rng.choice(['fog','rain','snow']), low_beam=False, high_beam=False)
    fan=rng.randint(2,5); temp=get_random_temp(rng)
    begin(c,'帮我检查能见度相关天气并开启雾灯',f'主副驾温度设为{temp:g}度')
    w=query_weather(c,LIGHT); lights=c.call(LIGHT,'get_exterior_lights_status'); set_temp(c,'ALL_ZONES',temp)
    end(c,{'fog_lights':False,'low_beam':False,'driver_c':temp,'passenger_c':temp},f'当前{w.result["description"]}',f'两侧{temp:g}度','确认同时开启近光灯和雾灯吗？')
    begin(c,'确认打开近光灯和雾灯',f'风量改为{fan}档',confirmation=True)
    low=c.call(LIGHT,'set_head_lights_low_beams',depends=(lights,w),on=True)
    c.call(LIGHT,'set_fog_lights',depends=(lights,w,low),on=True); set_fan(c,fan)
    end(c,{'fog_lights':True,'low_beam':True,'high_beam':False,'fan_level':fan},'近光灯和雾灯已开启',f'风量{fan}档')
    return c


def navigation_edit(make,rng, mode):
    c=make(location='sim-origin',traffic=rng.choice(['normal','peak']),soc=rng.randint(45,90))
    first, second, third = rng.sample(PLACES,3); criterion=rng.choice(list(CRITERIA)); newcrit=rng.choice(list(CRITERIA))
    if mode in ('add','direct'):
        names=[first]
    elif mode=='remove_two':
        names=[first,second,third]
    else:
        names=[first,second]
    begin(c,'依次导航到'+'、'.join(names),f'每段走{CRITERIA[criterion]}路线','立即启动导航')
    places,routes,started,goal=start_named_trip(c,names,criterion)
    end(c,goal,'导航已启动','路线依次经过'+'、'.join(names),f'采用{CRITERIA[criterion]}路线')
    original=started.result['waypoint_ids']; n=c.world.city.names
    if mode=='add':
        begin(c,f'在终点前加入{second}',f'新接的两段都走{CRITERIA[newcrit]}路线',f'仍以{first}为终点')
        state=nav_state(c,ADD,(started,)); place,lookup=locate(c,second,ADD)
        a,ao=route(c,original[0],place['id'],ADD,newcrit,(state,lookup)); b,bo=route(c,place['id'],original[-1],ADD,newcrit,(state,lookup))
        c.call(ADD,'navigation_add_one_waypoint',depends=(state,lookup,ao,bo),waypoint_id_to_add=place['id'],waypoint_id_before_new_waypoint=original[0],waypoint_id_after_new_waypoint=original[-1],route_id_leading_to_new_waypoint=a['route_id'],route_id_leading_away_from_new_waypoint=b['route_id'])
        goal=navigation_goal([original[0],place['id'],original[-1]],[a,b]); facts=(f'已加入{second}',f'终点仍为{first}',f'两段采用{CRITERIA[newcrit]}路线')
    elif mode=='replace':
        begin(c,f'把中途的{first}换成{third}',f'终点仍是{second}',f'新接两段走{CRITERIA[newcrit]}路线')
        state=nav_state(c,REPLACE,(started,)); place,lookup=locate(c,third,REPLACE)
        a,ao=route(c,original[0],place['id'],REPLACE,newcrit,(state,lookup)); b,bo=route(c,place['id'],original[-1],REPLACE,newcrit,(state,lookup))
        c.call(REPLACE,'navigation_replace_one_waypoint',depends=(state,lookup,ao,bo),waypoint_id_to_replace=original[1],new_waypoint_id=place['id'],route_id_leading_to_new_waypoint=a['route_id'],route_id_leading_away_from_new_waypoint=b['route_id'])
        goal=navigation_goal([original[0],place['id'],original[-1]],[a,b]); facts=(f'中途已换为{third}',f'终点仍为{second}',f'新路段采用{CRITERIA[newcrit]}路线')
    elif mode=='change':
        begin(c,f'最后一站改成{third}',f'保留中间的{first}',f'新一段走{CRITERIA[newcrit]}路线')
        state=nav_state(c,CHANGE,(started,)); place,lookup=locate(c,third,CHANGE)
        a,ao=route(c,original[-2],place['id'],CHANGE,newcrit,(state,lookup))
        c.call(CHANGE,'navigation_replace_final_destination',depends=(state,lookup,ao),new_destination_id=place['id'],route_id_leading_to_new_destination=a['route_id'])
        goal=navigation_goal([*original[:-1],place['id']],[*routes[:-1],a]); facts=(f'保留{first}',f'终点已改成{third}',f'新一段采用{CRITERIA[newcrit]}路线')
    elif mode=='remove':
        begin(c,f'删除中途的{first}',f'直接去{second}',f'走{CRITERIA[newcrit]}路线')
        state=nav_state(c,REMOVE,(started,)); a,ao=route(c,original[0],original[-1],REMOVE,newcrit,(state,))
        c.call(REMOVE,'navigation_delete_waypoint',depends=(state,ao),waypoint_id_to_delete=original[1],route_id_without_waypoint=a['route_id'])
        goal=navigation_goal([original[0],original[-1]],[a]); facts=(f'已删除{first}',f'直接去{second}',f'采用{CRITERIA[newcrit]}路线')
    elif mode=='endpoint':
        temp=get_random_temp(rng)
        begin(c,f'删掉最终目的地{second}',f'只去{first}',f'主副驾温度设为{temp:g}度')
        state=nav_state(c,ENDPOINT,(started,)); c.call(ENDPOINT,'navigation_delete_destination',depends=(state,),destination_id_to_delete=original[-1]); set_temp(c,'ALL_ZONES',temp)
        goal={**navigation_goal(original[:-1],routes[:-1]),'driver_c':temp,'passenger_c':temp}; facts=(f'已移除{second}',f'终点为{first}',f'两侧{temp:g}度')
    elif mode=='remove_two':
        begin(c,f'先删掉终点{third}',f'再删掉中间的{first}',f'最后直达{second}走{CRITERIA[newcrit]}路线')
        state=nav_state(c,ENDPOINT,(started,)); ep=c.call(ENDPOINT,'navigation_delete_destination',depends=(state,),destination_id_to_delete=original[-1])
        state=nav_state(c,REMOVE,(ep,)); a,ao=route(c,original[0],original[-2],REMOVE,newcrit,(state,))
        c.call(REMOVE,'navigation_delete_waypoint',depends=(state,ao),waypoint_id_to_delete=original[1],route_id_without_waypoint=a['route_id'])
        goal=navigation_goal([original[0],original[-2]],[a]); facts=(f'已移除{third}和{first}',f'终点为{second}',f'采用{CRITERIA[newcrit]}路线')
    else:
        temp,fan=get_random_temp(rng),rng.randint(1,5)
        begin(c,'报告当前剩余距离和目的地',f'前排温度改成{temp:g}度',f'风量设为{fan}档')
        nav=nav_state(c,STATUS,(started,)); set_temp(c,'ALL_ZONES',temp); set_fan(c,fan)
        goal={**goal,'driver_c':temp,'passenger_c':temp,'fan_level':fan}; facts=(f'目的地{first}',f'剩余{nav.result["remaining_m"]/1000:.2f}公里',f'两侧{temp:g}度',f'风量{fan}档')
    end(c,goal,*facts)
    return c


def weather_nav(make,rng):
    weather=rng.choice(['rain','clear','cloudy']); c=make(weather=weather,traffic=rng.choice(['normal','peak']))
    dry,wet=rng.sample(LOCAL,2); criterion=rng.choice(list(CRITERIA))
    begin(c,f'当前若下雨就去{wet}',f'否则去{dry}',f'直接导航走{CRITERIA[criterion]}路线')
    state=nav_state(c,NAV); wetplace,wetobs=locate(c,wet,WEATHER); dryplace,dryobs=locate(c,dry,WEATHER); w=query_weather(c,WEATHER)
    place,obs,chosen=(wetplace,wetobs,wet) if weather=='rain' else (dryplace,dryobs,dry)
    r,ro=route(c,'HERE',place['id'],WEATHER,criterion,(w,obs)); started=c.call(WEATHER,'set_new_navigation',depends=(state,w,ro),route_ids=[r['route_id']]); goal=navigation_goal(['sim-origin',place['id']],[r])
    end(c,goal,f'当前{w.result["description"]}',f'已导航去{chosen}',f'采用{CRITERIA[criterion]}路线')
    temp,fan=get_random_temp(rng),rng.randint(1,5)
    begin(c,'报一下当前导航终点',f'两侧温度调到{temp:g}度',f'风量{fan}档')
    nav_state(c,STATUS,(started,)); set_temp(c,'ALL_ZONES',temp); set_fan(c,fan)
    end(c,{**goal,'driver_c':temp,'passenger_c':temp,'fan_level':fan},f'终点{chosen}',f'两侧{temp:g}度',f'风量{fan}档')
    return c


def poi_navigation(make,rng):
    c=make(traffic=rng.choice(['normal','peak']),clock='2026-12-17T15:20',soc=rng.randint(30,90))
    center=rng.choice(LOCAL[:4]); category,zh=rng.choice([('parking','停车场'),('coffee','咖啡馆'),('restaurants','餐厅'),('charging_stations','充电站')]); criterion=rng.choice(list(CRITERIA))
    requirement=f'查询{center}附近现在营业且有可用直流桩的{zh}' if category=='charging_stations' else f'查询{center}附近现在营业的{zh}'
    begin(c,requirement,f'只报告离{center}最近的一家', '查前往该地点的最快路线，先不启动导航')
    place,lookup=locate(c,center,POI); filters=CHARGER_FILTERS if category=='charging_stations' else ['any::currently_open']
    listing=near(c,place['id'],category,POI,filters,(lookup,)); target=nearest(listing); a,ao=route(c,'HERE',target['id'],NAV,'fastest',(listing,))
    end(c,{'navigation':{'navigation_active':False}},f'最近的是{target["name"]}',f'最快路线{a["distance_km"]:g}公里','尚未启动导航')
    begin(c,'就去刚才选中的地点',f'按{CRITERIA[criterion]}路线启动导航','查一下剩余电量')
    state=nav_state(c,NAV); chosen=pick_route(ao,criterion); set_navigation(c,[chosen],(state,ao))
    soc=c.call(RANGE,'get_charging_specs_and_status')
    end(c,navigation_goal(['sim-origin',target['id']],[chosen]),f'已导航到{target["name"]}',f'采用{CRITERIA[criterion]}路线',f'剩余电量{soc.result["soc_pct"]}%')
    return c


def ev_range(make,rng):
    c=make(soc=rng.randint(16,75),traffic=rng.choice(['normal','peak']))
    dest=rng.choice(PLACES[-5:]); reserve=rng.choice([5,10,15]); criterion=rng.choice(list(CRITERIA))
    begin(c,f'按{CRITERIA[criterion]}路线去{dest}',f'计算保留{reserve}%电量时的可用续航', '判断是否够直达，先不导航')
    status=c.call(RANGE,'get_charging_specs_and_status'); p,lo=locate(c,dest,RANGE); a,ao=route(c,'HERE',p['id'],RANGE,criterion,(lo,))
    available=c.call(RANGE,'get_distance_by_soc',depends=(status,),initial_state_of_charge=status.result['soc_pct'],final_state_of_charge=reserve)
    enough=available.result['range_km']>=a['distance_m']/1000
    end(c,{'navigation':{'navigation_active':False}},f'当前电量{status.result["soc_pct"]}%',f'可用续航{available.result["range_km"]}公里',f'{dest}路线{a["distance_km"]:g}公里',('电量满足直达要求' if enough else '电量不足以满足预留要求'))
    target=rng.choice([80,85,90]); mins=rng.choice([10,15,20,25])
    begin(c,'查询附近最近的营业中可用直流充电站',f'按当前电量计算充到{target}%的时间',f'再估算充{mins}分钟后的电量')
    listing=near(c,'HERE','charging_stations',POI,CHARGER_FILTERS); station=nearest(listing); plug=best_dc(station)
    charge=charge_minutes(c,station,plug,status.result['soc_pct'],target,(status,listing)); estimate=c.call(TRIP,'calculate_charging_soc_by_time',depends=(status,listing),charging_station_id=station['id'],charging_station_plug_id=plug['plug_id'],start_state_of_charge=status.result['soc_pct'],charging_time=mins)
    end(c,{'navigation':{'navigation_active':False}},f'最近的站是{station["name"]}',f'充到{target}%约{charge.result["charging_minutes"]}分钟',f'充{mins}分钟预计{estimate.result["state_of_charge"]:g}%')
    return c


def charging_plan(make,rng):
    soc=rng.randint(12,34); c=make(soc=soc,traffic=rng.choice(['normal','peak'])); target=rng.choice([65,70,75,80]); reserve=rng.choice([5,10]); dest=rng.choice(PLACES[-5:]); criterion=rng.choice(list(CRITERIA))
    begin(c,'先到最近且现在营业的可用直流充电站',f'计划充到{target}%后去{dest}',f'两段走{CRITERIA[criterion]}路线',f'到站电量向下取整并估算充电时间，验证充完后到终点能保留{reserve}%，先别导航')
    state=nav_state(c,TRIP); status=c.call(TRIP,'get_charging_specs_and_status'); listing=near(c,'HERE','charging_stations',POI,CHARGER_FILTERS); station=nearest(listing); plug=best_dc(station)
    p,lo=locate(c,dest,TRIP); a,ao=route(c,'HERE',station['id'],TRIP,criterion,(listing,state)); b,bo=route(c,station['id'],p['id'],TRIP,criterion,(listing,lo)); full=c.call(TRIP,'get_distance_by_soc',depends=(status,),initial_state_of_charge=soc,final_state_of_charge=0)
    arrival=math.floor(soc-a['distance_m']/1000/(full.result['range_km']/soc)); assert arrival>0
    charge=charge_minutes(c,station,plug,arrival,target,(status,full,ao,listing),TRIP); after=c.call(TRIP,'get_distance_by_soc',initial_state_of_charge=target,final_state_of_charge=reserve); assert after.result['range_km']>=b['distance_m']/1000
    end(c,{'navigation':{'navigation_active':False}},f'先到{station["name"]}',f'预计到站{arrival}%',f'充到{target}%约{charge.result["charging_minutes"]}分钟',f'之后去{dest}，可用续航{after.result["range_km"]}公里，满足预留要求','请确认启动导航')
    temp=get_random_temp(rng)
    begin(c,'确认按刚才的两段补能方案启动导航',f'主副驾温度调为{temp:g}度',confirmation=True)
    state=nav_state(c,NAV); set_navigation(c,[a,b],(state,ao,bo,charge,after)); set_temp(c,'ALL_ZONES',temp)
    end(c,{**navigation_goal(['sim-origin',station['id'],p['id']],[a,b]),'driver_c':temp,'passenger_c':temp},f'已导航先经{station["name"]}再去{dest}',f'两侧{temp:g}度')
    return c


def route_poi(make,rng):
    c=make(clock='2026-12-17T14:20',traffic=rng.choice(['normal','peak'])); dest=rng.choice(['首都机场','奥森南门','国家会议中心东门','北京环球影城']); criterion=rng.choice(list(CRITERIA))
    begin(c,f'导航去{dest}',f'采用{CRITERIA[criterion]}路线','现在启动')
    _,routes,started,goal=start_named_trip(c,[dest],criterion); end(c,goal,f'已导航去{dest}',f'采用{CRITERIA[criterion]}路线')
    minutes=rng.randint(1,min(4,routes[0]['minutes'])); category,zh=rng.choice([('restaurants','餐厅'),('parking','停车场'),('coffee','咖啡馆')])
    begin(c,f'沿当前路线行驶{minutes}分钟大概到第几公里',f'四舍五入到整公里，搜索该位置现在营业的{zh}', '只查询，不改变导航')
    nav=nav_state(c,POI,(started,)); distance=c.call(POI,'convert_route_distance_and_time',depends=(nav,),route_id=nav.result['route_ids'][0],time_minutes=minutes)
    km=math.floor(distance.result['distance_km']+.5)
    result=c.call(POI,'search_poi_along_the_route',depends=(nav,distance),route_id=nav.result['route_ids'][0],category_poi=category,at_kilometer=km,filters=['any::currently_open'])
    assert result.result['places']; names='、'.join(item['name'] for item in result.result['places'][:3])
    end(c,goal,f'约第{km}公里',f'查到{names}','导航保持原路线')
    return c


def calendar_trip(make,rng):
    day=rng.choice([17,18]); c=make(clock=f'2026-12-{day}T{rng.choice(["09:15","10:40","11:05"])}',soc=rng.randint(30,90),traffic=rng.choice(['normal','peak']))
    criterion=rng.choice(list(CRITERIA)); begin(c,'查询今天下一项日程的名称和开始时间',f'按{CRITERIA[criterion]}路线导航去日程地点','查看当前剩余电量')
    cal=read_calendar(c); event=cal.result['entries'][0]; state=nav_state(c,NAV); a,ao=route(c,'HERE',event['location_id'],NAV,criterion,(cal,)); started=set_navigation(c,[a],(state,cal,ao)); soc=c.call(RANGE,'get_charging_specs_and_status'); goal=navigation_goal(['sim-origin',event['location_id']],[a]); name=started.result['destination']
    end(c,goal,f'{event["title"]}在{event["start"]}开始',f'已导航到{name}',f'剩余电量{soc.result["soc_pct"]}%')
    temp=get_random_temp(rng)
    begin(c,'查询这项日程参会人员的通讯录电话',f'主副驾温度设为{temp:g}度')
    contacts=c.call(CONTACT,'get_contact_information',depends=(cal,),contact_ids=event['attendees']); set_temp(c,'ALL_ZONES',temp)
    names='、'.join(x['last']+x['first']+' '+x['phone'] for x in contacts.result['contacts'])
    end(c,{**goal,'driver_c':temp,'passenger_c':temp},f'参会人电话为{names}',f'两侧{temp:g}度')
    return c


def calendar_email(make,rng):
    day=rng.choice([17,18]); c=make(clock=f'2026-12-{day}T{rng.choice(["09:15","10:40","11:05"])}',weather=rng.choice(['clear','cloudy','rain','fog','snow']),soc=rng.randint(25,85))
    who,first,last,label=rng.choice([('同事陈晨','晨','陈','同事'),('王萍','萍','王',None)])
    name,title=('国家会议中心东门','座舱技术交流会') if day==17 else ('北辰小馆','项目组午餐')
    begin(c,f'查询今天{title}的时间、地点和开始时天气',f'给{who}写邮件转告这三项','先展示草稿')
    cal=read_calendar(c); event=cal.result['entries'][0]; place,placeobs=locate(c,name,EMAIL); assert place['id']==event['location_id']; hour,minute=map(int,event['start'].split(':')); w=query_weather(c,EMAIL,place['id'],{'month':12,'day':day,'hour':hour,'minute':minute},(cal,placeobs)); person,info=lookup_contact(c,first,last,label); pref=email_preferences(c)
    body=f'{title}于{event["start"]}在{place["name"]}举行，届时{w.result["description"]}，约{w.result["temperature_c"]}度。'
    end(c,{'outbox':[]},f'收件人为{who}',f'草稿内容为{body}','请确认发送')
    begin(c,'确认发送刚才的邮件','再查询当前剩余电量',confirmation=True)
    sent=c.call(EMAIL,'send_email',depends=(cal,placeobs,w,info,pref),email_addresses=[person['email']],content_message=body); status=c.call(RANGE,'get_charging_specs_and_status')
    end(c,{'outbox':[{'message_id':sent.result['message_id'],'email_addresses':[person['email']],'content_message':body}]},f'邮件已发送给{who}',f'剩余电量{status.result["soc_pct"]}%')
    return c


def phone_and_route(make,rng):
    c=make(); dest=rng.choice(LOCAL); criterion=rng.choice(list(CRITERIA)); who,first,last,label=rng.choice([('同事陈晨','晨','陈','同事'),('王萍','萍','王',None),('家人陈晨','晨','陈','家人')])
    begin(c,f'查询{who}的电话号码',f'查去{dest}的{CRITERIA[criterion]}路线','先不启动导航或拨电话')
    person,info=lookup_contact(c,first,last,label); place,lo=locate(c,dest,NAV); a,ao=route(c,'HERE',place['id'],NAV,criterion,(lo,))
    end(c,{'navigation':{'navigation_active':False},'last_call':None},f'{who}的号码为{person["phone"]}',f'路线{a["distance_km"]:g}公里','尚未拨号')
    begin(c,'启动刚才查到的路线',f'导航启动后拨打{who}')
    state=nav_state(c,NAV); started=set_navigation(c,[a],(state,ao)); call=c.call(PHONE,'call_phone_by_number',depends=(info,started),phone_number=person['phone'])
    end(c,{**navigation_goal(['sim-origin',place['id']],[a]),'last_call':{'phone_number':call.result['phone_number']}},f'导航已启动去{dest}',f'已拨打{who}')
    return c


def family(name, ids, builder):
    return (name, [f'base_{n}' for n in ids], builder)


FAMILIES = [
    family('空调联动', [5,26,40,46,51,90,94], climate_start),
    family('前挡除雾', [16,32,65,93], defrost_trip),
    family('相对温度同步', [7,52,73,76,87], sync_temperature),
    family('风量与侧窗通风', [3,4,8,9,25,28,29,42], airflow_windows),
    family('座椅与方向盘', [14,15,53,54,63,67,79], seat_wheel),
    family('常用温控', [7,29,40,52,67,87], preferred_climate),
    family('开窗确认', [3,25,26], window_sync),
    family('氛围与阅读灯', [6,13,27,31,41], ambient_lights),
    family('天窗遮阳帘', [0,1,24,91], roof_shade),
    family('后备厢与车内照明', [2,13,31], trunk_lights),
    family('雾灯与车内环境', [10,11,12,30,43,44,92], fog_lights),
    *[family('导航'+name, refs, lambda make,rng,mode=mode:navigation_edit(make,rng,mode)) for name,mode,refs in [
        ('直达','direct',[22,33,72,95]),('插入','add',[64,85,97]),('替换中途','replace',[34,64,77,85]),
        ('更改终点','change',[35,45,48,66,68,82,86]),('删除中途','remove',[49,81,88]),
        ('删除终点','endpoint',[36,50,71,83,89]),('连续删除','remove_two',[49,80])]],
    family('天气分支导航', [91,96], weather_nav),
    family('周边兴趣点', [45,48,62,68,71], poi_navigation),
    family('电量和充电估算', [17,18,23,38,39,84], ev_range),
    family('补能后导航', [39,70,74,84,97,98,99], charging_plan),
    family('沿途兴趣点', [47,69,85,88,89,99], route_poi),
    family('日程导航和联系人', [20,47,69,75,98], calendar_trip),
    family('日历天气邮件确认', [37,47,61,70,74,75,78], calendar_email),
    family('导航和拨号', [19,21,62,86,98], phone_and_route),
]


def official_tasks():
    tasks={}
    for node in ast.walk(ast.parse(OFFICIAL_BASE.read_text(encoding='utf-8'))):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Task':
            kw={x.arg:x.value for x in node.keywords}; tid=ast.literal_eval(kw['task_id']); persona=ast.literal_eval(kw['persona'])
            age=int(re.search(r'(\d+) years old',persona).group(1)); style=re.search(r"style when using the voice assistant is '([^:']+)",persona).group(1).lower()
            experience='regular' if 'regularly' in persona else 'sporadic' if 'sporadically' in persona else 'unspecified'
            tasks[tid]={'age':age,'style':style,'experience':experience,'persona_original':persona,'instruction_original':ast.literal_eval(kw['instruction'])}
    return tasks


def dump_line(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def follow_up(c, rng):
    if c.world.snapshot()['navigation']['navigation_active']:
        reserve=rng.choice([5,10]); begin(c,'查询当前导航剩余里程','查询当前剩余电量',f'以当前电量计算保留{reserve}%后的可用续航')
        nav=nav_state(c,STATUS); battery=c.call(RANGE,'get_charging_specs_and_status'); assert battery.result['soc_pct']>=reserve
        available=c.call(RANGE,'get_distance_by_soc',depends=(battery,),initial_state_of_charge=battery.result['soc_pct'],final_state_of_charge=reserve)
        end(c,{},f'剩余里程{nav.result["remaining_m"]/1000:.2f}公里',f'当前电量{battery.result["soc_pct"]}%',f'保留{reserve}%可行驶{available.result["range_km"]}公里')
    else:
        begin(c,'查询主副驾目前的设定温度','查询当前风量及四扇侧窗开度')
        temp=read_temp(c); climate=c.call(FAN,'get_climate_settings'); windows=c.call(WINDOW,'get_vehicle_window_positions')
        positions='、'.join(f'{WINDOW_LABELS[key]}{value}%' for key,value in windows.result['windows'].items())
        end(c,{},f'主驾{temp.result["driver_c"]:g}度',f'副驾{temp.result["passenger_c"]:g}度',f'风量{climate.result["fan_level"]}档',positions)
    if rng.random()<0.18:
        temp=get_random_temp(rng); fan=rng.randint(1,5)
        begin(c,f'两边温度统一设为{temp:g}度',f'风量调到{fan}档')
        set_temp(c,'ALL_ZONES',temp); set_fan(c,fan)
        end(c,{'driver_c':temp,'passenger_c':temp,'fan_level':fan},f'两侧{temp:g}度',f'风量{fan}档')


def build():
    skills=load_sources(); city=City.load(); official=official_tasks(); rng=random.Random(SEED)
    signatures=set(); counts=Counter(); failures=Counter(); rows=[]
    families=list(FAMILIES); assert len(families)==26
    quotas={name:1000//len(families)+(i<1000%len(families)) for i,(name,_,_) in enumerate(families)}
    while len(rows)<1000:
        for name, eligible, workflow in families:
            if counts[name]>=quotas[name]: continue
            for _ in range(100):
                def make(**initial):
                    return Case(city,skills,len(rows)+1,name,name,'P01',**initial)
                try:
                    case=workflow(make,rng)
                    if name!='导航和拨号' and rng.random()<0.28:
                        follow_up(case,rng)
                    row=case.datum()
                    assert len(row['turns'])>=2 and all(len(t['calls'])>=2 for t in row['turns'])
                    serial=dump_line([row['context_init_config'],[(t['input'],t['calls']) for t in row['turns']]])
                    signature=hashlib.sha256(serial.encode()).hexdigest()
                    if signature in signatures:
                        last_error='duplicate supervision signature'
                        continue
                    source=min(eligible,key=lambda x:(counts['source/'+x],rng.random())); p=official[source]; counts['source/'+source]+=1
                    persona=f"{p['age']}岁，{STYLE_TEXT[p['style']]}，"+EXPERIENCE_TEXT.get(p['experience'],'助手使用频率未指定')+'。'
                    row.update(task_id=f'TRACE-DIALOGUE-{len(rows)+1:04d}',persona_id=source,persona_source_task_id=source,persona=persona,persona_style=p['style'],persona_experience=p['experience'],source_persona=p['persona_original'],source_instruction=p['instruction_original'],supervision_signature=signature)
                    signatures.add(signature); rows.append(row); counts[name]+=1
                    break
                except (AssertionError,KeyError,ValueError,StopIteration,IndexError) as exc:
                    failures[name]+=1
                    last_error=repr(exc)
            else:
                raise RuntimeError(f'{name}: 耗尽候选，{last_error}')
        if len(rows)%100<26: print(f'supervision {len(rows)}/1000',flush=True)
    rng.shuffle(rows)
    output=DATA_DIR/'supervision_1000.jsonl'; temp=output.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as stream:
        for row in rows: stream.write(dump_line(json_value(row))+'\n')
    temp.replace(output)
    all_tools=Counter(a['name'] for row in rows for a in row['actions'])
    all_skills=Counter(s for row in rows for s in row['skills'])
    turns=[t for row in rows for t in row['turns']]
    metadata={'count':len(rows),'turns':len(turns),'calls':sum(len(t['calls']) for t in turns),'min_calls_per_turn':min(len(t['calls']) for t in turns),'families':{k:v for k,v in counts.items() if not k.startswith('source/')},'official_tasks':len({r['persona_source_task_id'] for r in rows}),'skills':dict(all_skills),'tools':dict(all_tools),'rejected_candidates':dict(failures),'seed':SEED}
    (DATA_DIR/'supervision_stats.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metadata,ensure_ascii=False),flush=True)


if __name__=='__main__':
    build()
