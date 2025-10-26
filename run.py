import sys
import heapq

DOORS = (2, 4, 6, 8)
HALL_LEN = 11
STOP_OK = {0, 1, 3, 5, 7, 9, 10}
COST = {'A': 1, 'B': 10, 'C': 100, 'D': 1000}
IDX = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
TYPE = ('A', 'B', 'C', 'D')


def parse(lines: list[str]):
    hall_line = None
    for s in lines:
        if len(s) >= 13 and s[0] == '#' and s[-1] == '#' and '.' in s:
            hall_line = s
            break
    if hall_line is None:
        raise ValueError("No hall line")

    hall = tuple(hall_line[1:-1])

    room_rows = []
    for s in lines:
        if any(ch in s for ch in "ABCD"):
            cols = []
            for j in (3, 5, 7, 9):
                if j < len(s):
                    cols.append(s[j])
                else:
                    cols.append(' ')
            room_rows.append(tuple(cols))

    if not room_rows:
        depth = 2
        rooms = tuple(tuple('.') for _ in range(4))
    else:
        depth = len(room_rows)
        rooms = []
        for r in range(4):
            col = tuple(room_rows[d][r] for d in range(depth))
            rooms.append(col)
        rooms = tuple(rooms)

    rooms = tuple(tuple(c if c in "ABCD" else '.' for c in col) for col in rooms)

    goal_rooms = tuple(tuple(TYPE[r] for _ in range(depth)) for r in range(4))
    goal_hall = tuple('.' for _ in range(HALL_LEN))
    return hall, rooms, (goal_hall, goal_rooms), depth


def path_clear(hall, a, b):
    if a < b:
        rng = range(a + 1, b + 1)
    else:
        rng = range(b, a)
    for i in rng:
        if hall[i] != '.':
            return False
    return True


def room_valid_for(rooms, r_idx, ch):
    room = rooms[r_idx]
    return all(c in ('.', ch) for c in room)


def deepest_empty_slot(room):
    for i in range(len(room) - 1, -1, -1):
        if room[i] == '.':
            return i
    return None


def room_is_pure_or_empty(room, target_ch):
    return all(c in ('.', target_ch) for c in room)


def neighbors(state):
    hall, rooms = state
    for h in range(HALL_LEN):
        ch = hall[h]
        if ch == '.':
            continue
        t = IDX[ch]
        door = DOORS[t]
        if not room_valid_for(rooms, t, ch):
            continue
        if not path_clear(hall, h, door):
            continue
        dst_depth = deepest_empty_slot(rooms[t])
        steps = abs(h - door) + dst_depth + 1
        move_cost = steps * COST[ch]

        new_hall = list(hall)
        new_hall[h] = '.'
        new_rooms = [list(r) for r in rooms]
        new_rooms[t][dst_depth] = ch

        yield (tuple(new_hall), tuple(tuple(r) for r in new_rooms)), move_cost

    for r in range(4):
        room = rooms[r]
        target_ch = TYPE[r]
        if room_is_pure_or_empty(room, target_ch):
            continue

        depth_idx = None
        ch = None
        for i, c in enumerate(room):
            if c != '.':
                depth_idx = i
                ch = c
                break
        if ch is None:
            continue

        door = DOORS[r]
        dest = IDX[ch]
        if dest != r and room_valid_for(rooms, dest, ch) and path_clear(hall, door, DOORS[dest]):
            dst_depth = deepest_empty_slot(rooms[dest])
            steps = (depth_idx + 1) + abs(DOORS[dest] - door) + (dst_depth + 1)
            move_cost = steps * COST[ch]

            new_rooms = [list(rr) for rr in rooms]
            new_rooms[r][depth_idx] = '.'
            new_rooms[dest][dst_depth] = ch
            yield (hall, tuple(tuple(x) for x in new_rooms)), move_cost

        for h in range(door - 1, -1, -1):
            if hall[h] != '.':
                break
            if h in DOORS:
                continue
            steps = (depth_idx + 1) + abs(h - door)
            move_cost = steps * COST[ch]

            new_hall = list(hall)
            new_hall[h] = ch
            new_rooms = [list(rr) for rr in rooms]
            new_rooms[r][depth_idx] = '.'
            yield (tuple(new_hall), tuple(tuple(x) for x in new_rooms)), move_cost

        for h in range(door + 1, HALL_LEN):
            if hall[h] != '.':
                break
            if h in DOORS:
                continue
            steps = (depth_idx + 1) + abs(h - door)
            move_cost = steps * COST[ch]

            new_hall = list(hall)
            new_hall[h] = ch
            new_rooms = [list(rr) for rr in rooms]
            new_rooms[r][depth_idx] = '.'
            yield (tuple(new_hall), tuple(tuple(x) for x in new_rooms)), move_cost


def dijkstra(start, goal):
    goal_hall, goal_rooms = goal
    start_state = (start[0], start[1])
    pq = [(0, start_state)]
    best = {start_state: 0}

    while pq:
        cost, state = heapq.heappop(pq)
        if cost != best.get(state, 10 ** 30):
            continue
        hall, rooms = state
        if hall == goal_hall and rooms == goal_rooms:
            return cost

        for nxt, dc in neighbors(state):
            nc = cost + dc
            if nc < best.get(nxt, 10 ** 30):
                best[nxt] = nc
                heapq.heappush(pq, (nc, nxt))
    return None


def solve(lines: list[str]) -> int:
    hall, rooms, goal, depth = parse(lines)
    ans = dijkstra((hall, rooms), goal)
    if ans is None:
        raise RuntimeError("No solution")
    return ans


def main():
    lines = [line.rstrip('\n') for line in sys.stdin]
    print(solve(lines))

# commit to force push-check
if __name__ == "__main__":
    main()
