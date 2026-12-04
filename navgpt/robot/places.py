"""Session-local walked paths, simulation-compatible labels, and recorded routes."""
from dataclasses import asdict
import math
import re
import threading
import time

from navgpt.places import derive_places, place_route
from .policy import PLACE_PAGE_SIZE


def xy(pose):
    return [pose.x, pose.y]


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def compact_trajectory(points):
    """Keep endpoint coordinates and omit redundant samples for the Planner."""
    path = []
    last = None
    for x, y in points:
        last = [round(x, 2), round(y, 2)]
        if not path or distance(path[-1], last) >= .05:
            path.append(last)
    stride = max(1, math.ceil(len(path) / 128))
    path = path[::stride]
    if path and path[-1] != last:
        path.append(last)
    return path


def point_distance(point, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    ratio = max(0., min(1., ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy))) if dx or dy else 0.
    return distance(point, [a[0]+ratio*dx, a[1]+ratio*dy])


def prune_route_loops(points, join_m, min_loop_m):
    """Drop long detours that come back to nearly the same recorded position."""
    kept, lengths, cells = [], [], {}

    def cell(point):
        return tuple(math.floor(value / join_m) for value in point)

    for point in points:
        travelled = lengths[-1] + distance(kept[-1], point) if kept else 0.
        x, y = cell(point)
        revisit = len(kept)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for index in cells.get((x + dx, y + dy), ()):
                    if index >= revisit or travelled - lengths[index] < min_loop_m:
                        break
                    if distance(kept[index], point) <= join_m:
                        revisit = index
                        break
        if revisit < len(kept):
            for removed in reversed(kept[revisit + 1:]):
                bucket = cell(removed)
                cells[bucket].pop()
                if not cells[bucket]:
                    del cells[bucket]
            del kept[revisit + 1:]
            del lengths[revisit + 1:]
            travelled = lengths[-1] + distance(kept[-1], point)
        cells.setdefault((x, y), []).append(len(kept))
        kept.append(point)
        lengths.append(travelled)
    return kept


class Places:
    def __init__(self, config):
        self.cfg = config
        self.lock = threading.RLock()
        self.active = False
        self.path, self.labels, self.frames, self.waypoints = [], {}, {}, []
        self.semantic_indices = []
        self.break_indices = []
        self.error = None
        self.frame_id = None
        self.monitor_revision = 0
        self.last_sample = None
        self.graph_lock = threading.Lock()
        self.graph_cache = None
        self.listing_cache = {}

    def begin(self, pose=None):
        with self.lock:
            self.active = True
            if pose is not None:
                self.append(pose)

    def invalidate(self, reason):
        with self.lock:
            if self.active and not self.error:
                self.error = reason
                self.monitor_revision += 1

    def append(self, pose, allow_old=False, *, force=False):
        with self.lock:
            if not self.active or self.error or pose is None:
                return
            if self.frame_id is not None and self.frame_id != pose.frame_id:
                self.invalidate('odometry frame changed')
                return
            if self.path:
                previous = self.last_sample or self.path[-1]
                dt = pose.received-previous.received
                if allow_old and dt < 0:
                    return  # A snapshot may race with the next validated SDK callback.
                if dt == 0 and pose == previous:
                    return
                turn = abs(math.atan2(math.sin(pose.yaw-previous.yaw),math.cos(pose.yaw-previous.yaw)))
                displacement = distance(xy(pose), xy(previous))
                ssh_pose = self.cfg.get('transport') == 'ssh' and pose.source == 'sdk'
                gap = dt > self.cfg['max_age_s']
                if (dt <= 0 or (gap and not ssh_pose) or
                        displacement > self.cfg['odometry_jump_margin_m']+self.cfg['odometry_max_speed_mps']*dt or
                        turn > self.cfg['odometry_jump_margin_rad']+self.cfg['odometry_max_yaw_rps']*dt):
                    self.invalidate('odometry path discontinuity')
                    return
                if gap and displacement > min(self.cfg['odometry_jump_margin_m'], self.cfg['position_tolerance_m']):
                    self.break_indices.append(len(self.path))
                self.last_sample = pose
                recorded = self.path[-1]
                recorded_turn = abs(math.atan2(math.sin(pose.yaw-recorded.yaw), math.cos(pose.yaw-recorded.yaw)))
                if not force and not gap and distance(xy(pose), xy(recorded)) < .002 and recorded_turn < .002:
                    return
            self.frame_id = pose.frame_id
            self.last_sample = pose
            self.path.append(pose)
            self.monitor_revision += 1

    def snapshot(self):
        with self.lock:
            return list(self.path), {k:dict(v) for k,v in self.labels.items()}, dict(self.frames), self.error

    def graph(self, path):
        with self.lock:
            semantic_indices = tuple(self.semantic_indices)
            break_indices = tuple(self.break_indices)
        key = (len(path), path[-1] if path else None, semantic_indices, break_indices,
               self.cfg['place_spacing_m'], self.cfg['place_snap_frac'], self.cfg['place_max_nodes'])
        # Serialize cache builders without holding the pose callback's path lock.
        with self.graph_lock:
            if self.graph_cache is None or self.graph_cache[0] != key:
                graph = derive_places([xy(p) for p in path], self.cfg['place_spacing_m'],
                                      self.cfg['place_snap_frac'], math.inf, self.cfg['place_max_nodes'],
                                      axes=(0,1), details=True, turn_deg=45,
                                      semantic_indices=semantic_indices, break_indices=break_indices)
                self.graph_cache = key, graph
            return self.graph_cache[1]

    def require_valid(self):
        with self.lock:
            if self.error:
                raise RuntimeError('historical navigation unavailable: '+self.error)
            if not self.active or not self.path:
                raise RuntimeError('no task odometry path yet')

    def listing(self, *, include_evidence=False):
        return self._listing(*self.snapshot(), include_evidence=include_evidence)

    def page(self, offset=0, *, include_evidence=False):
        if type(offset) is not int or offset < 0:
            raise ValueError('offset must be a nonnegative integer')
        listing = self.listing(include_evidence=include_evidence)
        places = listing['places']
        listing['places'] = places[offset:offset + PLACE_PAGE_SIZE]
        listing.update(places_total=len(places), places_offset=offset,
                       places_next_offset=offset + PLACE_PAGE_SIZE if offset + PLACE_PAGE_SIZE < len(places) else None)
        return listing

    def monitor_snapshot(self, previous_revision):
        with self.lock:
            revision = self.monitor_revision
            if revision == previous_revision:
                return None
            sampled = time.monotonic()
            path, labels, frames, error = self.snapshot()
        stride = max(1, math.ceil((len(path) - 1) / 1999))
        trajectory = [xy(p) for p in path[::stride]]
        if path and trajectory[-1] != xy(path[-1]):
            trajectory.append(xy(path[-1]))
        listing = self._listing(path, labels, frames, error, include_evidence=True)
        return revision, sampled, dict(listing, trajectory=trajectory)

    def _listing(self, path, labels, frames, error, *, include_evidence):
        if not path:
            return dict(places=[],nearest_place=None,you_are_at_xy=None,navigation_valid=False,
                        frame_id=self.frame_id,coordinate_frame='odom',place_error=error or 'no task odometry path yet')
        graph = self.graph(path)
        key = (graph, labels, frames, error)
        cached = self.listing_cache.get(include_evidence)
        if cached is not None and cached[0] == key:
            return dict(cached[1])
        here = xy(path[-1])
        places = []
        for node in graph['nodes']:
            label = labels.get(node['id'],{})
            frame = label.get('frame')
            if frame is None:
                frame = frames.get(node['id'], {}).get('index')
            route, length = place_route(graph,graph['current'],node['id'])
            if not graph['current_clean']:
                route, length = None, None
            if length is not None:
                length += graph['current_arc_m']
            places.append(dict(id=node['id'],xy=node['position'],visits=node['visits'],kind=node['kind'],
                               name=label.get('name'),caption=label.get('caption',''),clause=label.get('clause'),
                               anchor=label.get('anchor'),straight_m=distance(here,node['position']),
                               route_m=length if not error else None,route=route if not error else None,
                               has_image=frame is not None))
            if include_evidence and frame is not None:
                places[-1]['observation_id'] = frame
        nearest = min(places,key=lambda p:(p['straight_m'],p['id'])) if places else None
        result = dict(places=places,nearest_place=nearest['id'] if nearest else None,you_are_at_xy=here,
                      navigation_valid=not bool(error),place_error=error,coordinate_frame='odom',frame_id=path[-1].frame_id)
        self.listing_cache[include_evidence] = key, result
        return dict(result)

    @staticmethod
    def resolve(target, places, *, names=True, bounded=True, spacing=0.):
        if isinstance(target,bool):
            raise ValueError('place must be an integer, name or finite [x,y]')
        if isinstance(target,(list,tuple)):
            if (len(target)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in target)):
                raise ValueError('coordinates must be two finite numbers')
            chosen = min(places,key=lambda p:(distance(p['xy'],target),p['id']),default=None)
            if chosen is None or bounded and distance(chosen['xy'],target)>spacing:
                raise ValueError('no recorded place near the requested coordinates')
            return chosen['id']
        if type(target) is int or isinstance(target,str) and re.fullmatch(r'[+-]?\d+',target.strip()):
            pid = int(target)
            if any(p['id']==pid for p in places):
                return pid
            raise ValueError('unknown place '+str(pid))
        if names and isinstance(target,str):
            matches = [p for p in places if (p.get('name') or '').strip().casefold()==target.strip().casefold() and target.strip()]
            if matches:
                return min(matches,key=lambda p:(p['straight_m'],p['id']))['id']
        raise ValueError('unknown place; use a listed integer ID, name or [x,y]')

    def annotate(self, pose, name, caption='', place=None, clause=None):
        # Freeze the path while appending the semantic event: inserting an event
        # behind already observed nodes would change their integer IDs.
        with self.lock:
            return self._annotate(pose, name, caption, place, clause)

    def _annotate(self, pose, name, caption='', place=None, clause=None):
        if not isinstance(name,str) or not name.strip():
            raise ValueError('name must be a nonempty string')
        self.append(pose,allow_old=True,force=True)
        self.require_valid()
        listing = self.listing()
        path, labels, _, _ = self.snapshot()
        if place is None:
            nearest = min(listing['places'], key=lambda p:(p['straight_m'],p['id']))
            if nearest['straight_m'] <= .75:
                pid = nearest['id']
            else:
                cap = self.cfg['place_max_nodes']
                if cap > 0 and len(listing['places']) >= cap:
                    raise ValueError('place node limit reached')
                self.semantic_indices.append(len(path)-1)
                self.monitor_revision += 1
                listing = self.listing()
                pid = next(n['id'] for n in self.graph(path)['nodes']
                           if n['path_index'] == len(path)-1)
        else:
            pid = self.resolve(place,listing['places'],names=False,bounded=False)
        index = min(range(len(path)),key=lambda i:abs(path[i].received-pose.received))
        try:
            clause = int(clause) if clause is not None and not isinstance(clause,bool) else None
        except (ValueError,TypeError,OverflowError):
            clause = None
        with self.lock:
            self.require_valid()
            replaced = self.labels.get(pid)
            anchor = xy(path[0]) if pid == 0 else xy(pose)
            anchor_index = 0 if pid == 0 else index
            self.labels[pid] = dict(name=name.strip()[:60],caption=str(caption)[:140],clause=clause,
                                    anchor=anchor,anchor_path_index=anchor_index,frame=None)
            self.monitor_revision += 1
        node = next(p for p in listing['places'] if p['id']==pid)
        out = dict(status='succeeded',recorded_place=pid,at_xy=node['xy'],anchor=anchor,
                   distance_from_you_m=node['straight_m'],clause=clause,
                   note='task start is fixed' if pid == 0 else 'recorded where you are standing; return uses this anchor')
        if replaced:
            out['replaced_the_name']=replaced['name']
        return out

    def associate(self, pose, evidence_index):
        if pose is None:
            return None
        path, _, _, error = self.snapshot()
        if error or not path or pose['frame_id']!=path[-1].frame_id:
            return None
        node = min(self.graph(path)['nodes'],key=lambda n:distance(n['position'],[pose['x'],pose['y']]))
        gap = distance(node['position'],[pose['x'],pose['y']])
        if gap > .75:
            return None  # A distant view is not evidence of this sparse place.
        with self.lock:
            old = self.frames.get(node['id'])
            # A turn keeps its first paired view, including on later revisits.
            if old is None or (node['kind'] != 'turn' and gap<old['distance']):
                self.frames[node['id']] = dict(index=evidence_index,distance=gap)
                self.monitor_revision += 1
        return node['id']

    def set_label_frame(self, place, frame):
        with self.lock:
            label = self.labels[place]
            if label['frame'] != frame:
                label['frame'] = frame
                self.monitor_revision += 1

    def evidence(self, pid):
        listing = self.listing()
        self.resolve(pid,listing['places'],names=False)
        with self.lock:
            label = dict(self.labels.get(pid,{}))
            frame = label.get('frame')
            if frame is None:
                frame = self.frames.get(pid,{}).get('index')
        return label, frame

    def finish_vla(self, start_index):
        path,_,_,_=self.snapshot()
        candidates=[start_index] if start_index<len(path) else []
        for i in range(start_index+1,len(path)):
            previous=path[candidates[-1]]
            turn=abs(math.atan2(math.sin(path[i].yaw-previous.yaw),math.cos(path[i].yaw-previous.yaw)))
            if distance(xy(path[i]),xy(previous))>self.cfg['position_tolerance_m'] or turn>self.cfg['yaw_tolerance_rad']:
                candidates.append(i)
        if len(candidates)<2:
            with self.lock:
                self.waypoints=[]
            return []
        if candidates[-1]!=len(path)-1:
            candidates.append(len(path)-1)
        count=min(8,len(candidates))
        waypoints=[candidates[round(j*(len(candidates)-1)/max(1,count-1))] for j in range(count)]
        with self.lock:
            self.waypoints=waypoints
        return [dict(waypoint=i+1,pose=asdict(path[k])) for i,k in enumerate(waypoints)]

    def plan(self,target):
        self.require_valid()
        path,labels,_,_ = self.snapshot()
        graph = self.graph(path)
        with self.lock:
            breaks = set(self.break_indices)
        way = re.fullmatch(r'wp\s+(\d+)',target.strip(),flags=re.I) if isinstance(target,str) else None
        if way:
            n=int(way.group(1))
            with self.lock:
                if not 1<=n<=len(self.waypoints):
                    raise ValueError('no executed VLA waypoint '+str(n))
                goal_index=self.waypoints[n-1]
            if any(goal_index < gap < len(path) for gap in breaks):
                raise ValueError('recorded waypoint route crosses an odometry gap')
            goal=xy(path[goal_index])
            return dict(returned_to_waypoint=n,route=[],goal=goal,
                        points=[xy(p) for p in reversed(path[goal_index:])])
        listing=self.listing()
        pid=self.resolve(target,listing['places'],spacing=self.cfg['place_spacing_m'])
        route,route_m=place_route(graph,graph['current'],pid)
        if route is None:
            raise ValueError('no recorded route to place '+str(pid))
        label=labels.get(pid,{})
        goal_index=label.get('anchor_path_index',graph['nodes'][pid]['path_index'])
        goal=label.get('anchor',xy(path[goal_index]))
        tolerance = self.arrival_tolerance(pid)
        # Compose actual sampled spans. Connections between different visits use recorded samples,
        # never an unobserved chord between nearby node coordinates.
        indices=[len(path)-1]
        def connect(index):
            current=indices[-1]
            if current!=index:
                step=1 if index>current else -1
                # Reaching the same recorded location within the arrival tolerance does not
                # require replaying an intervening chronological loop. Keep actual samples
                # up to the first matching visit; the tiny join is also checked by the controller.
                candidates=range(current,index+step,step)
                reached=next((i for i in candidates if
                              graph['assignments'][i]==graph['assignments'][index] and
                              distance(xy(path[i]),xy(path[index]))<=self.cfg['position_tolerance_m']),index)
                if any(min(current, index) < gap <= max(current, index) for gap in breaks):
                    raise ValueError('recorded route crosses an odometry gap')
                indices.extend(range(current+step,reached+step,step))
                if indices[-1]!=index:
                    indices.append(index)
        connect(graph['current_index'])
        for a,b in zip(route,route[1:]):
            edge=next(e for e in graph['edges'] if {e['a'],e['b']}=={a,b})
            lo,hi=edge['span']
            if graph['assignments'][lo]!=a:
                lo,hi=hi,lo
            connect(lo)
            connect(hi)
        connect(goal_index)
        points=[xy(path[i]) for i in indices]
        if distance(xy(path[-1]),goal)<=tolerance:
            points=[xy(path[-1])]
        else:
            if points[-1]!=goal:
                points.append(goal)
            if pid == 0:
                points = prune_route_loops(points, min(.12, self.cfg['position_tolerance_m']),
                                           self.cfg['place_spacing_m'])
        return dict(went_to_place=pid, route=route, route_m=sum(distance(a,b) for a,b in zip(points,points[1:])),
                    goal=goal, points=points, arrival_tolerance_m=tolerance)

    def arrival_tolerance(self, place):
        if place == 0 and 'start_arrival_tolerance_m' in self.cfg:
            return self.cfg['start_arrival_tolerance_m']
        return self.cfg['position_tolerance_m']
