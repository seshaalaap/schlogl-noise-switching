import random

guests = 0        # start: empty party
time = 0.0        # clock, in hours
events = 0        # how many arrivals + departures so far

while time < 100:                      # one run = 100 hours of party
    arrive_rate = 10                   # 10 arrivals per hour, always
    leave_rate = 0.5 * guests          # each guest leaves at 0.5 per hour
    total = arrive_rate + leave_rate

    time += random.expovariate(total)  # WHEN: wait a random time
    if random.random() < arrive_rate / total:   # WHICH: weighted coin
        guests += 1
    else:
        guests -= 1
    events += 1

print("Guests at the end:", guests)
print("Total events:", events)
