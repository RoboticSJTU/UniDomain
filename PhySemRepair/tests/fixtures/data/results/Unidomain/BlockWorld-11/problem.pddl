(define (problem problem_name)
       (:domain domain_name)
       (:objects
			robot blue red green yellow orange purple table1
       )
       (:init
			(on_table yellow table1)
			(clear blue)
			(on blue purple)
			(table table1)
			(on red green)
			(on purple orange)
			(on orange red)
			(hand_free robot)
			(on green yellow)
       )
       (:goal
            (and (on purple orange) (on orange blue) (on blue green) (on green yellow) (on yellow red) (on_table red table1) (clear purple))
       )
)
