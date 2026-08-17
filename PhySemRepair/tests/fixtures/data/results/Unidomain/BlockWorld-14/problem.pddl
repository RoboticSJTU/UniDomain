(define (problem problem_name)
       (:domain domain_name)
       (:objects
			robot red blue green yellow orange purple table1
       )
       (:init
			(clear orange)
			(on green red)
			(on_table yellow table1)
			(on orange purple)
			(table table1)
			(on red blue)
			(on purple green)
			(on blue yellow)
			(hand_free robot)
       )
       (:goal
            (and (on purple orange) (on orange blue) (on blue green) (on green yellow) (on yellow red) (on_table red table1) (clear purple))
       )
)
