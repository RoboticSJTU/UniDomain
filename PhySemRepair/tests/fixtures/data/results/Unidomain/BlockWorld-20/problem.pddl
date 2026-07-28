(define (problem problem_name)
       (:domain domain_name)
       (:objects
			4 robot red blue 2 green yellow table 3 1
       )
       (:init
			(on 1 4)
			(on 2 3)
			(on red 2)
			(on 3 1)
			(on yellow red)
			(table table)
			(on_table 4 table)
			(on green blue)
			(clear green)
			(on blue yellow)
			(hand_free robot)
       )
       (:goal
            (and (on green red) (on red blue) (on blue yellow) (on_table yellow table) (on 1 2) (on 2 3) (on 3 4) (on_table 4 table) (clear green) (clear 1))
       )
)
