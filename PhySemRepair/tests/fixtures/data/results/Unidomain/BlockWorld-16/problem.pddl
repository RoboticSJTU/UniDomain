(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot red blue green block4 yellow block2 table1 block1
       )
       (:init
			(on blue block1)
			(on block1 block4)
			(on yellow red)
			(table table1)
			(on green blue)
			(on red green)
			(clear yellow)
			(on block4 block3)
			(hand_free robot)
			(on_table block2 table1)
			(on block3 block2)
       )
       (:goal
            (and (on green red) (on red blue) (on blue yellow) (on_table yellow table1) (on block1 block2) (on block2 block3) (on block3 block4) (on_table block4 table1))
       )
)
