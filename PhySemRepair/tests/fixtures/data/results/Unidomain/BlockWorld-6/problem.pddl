(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot block4 block6 block7 block2 table block5 block8 block1
       )
       (:init
			(on block5 block7)
			(clear block1)
			(on block6 block2)
			(on block8 block4)
			(on_table block3 table)
			(table table)
			(on block2 block8)
			(on block1 block5)
			(on block7 block6)
			(on block4 block3)
			(hand_free robot)
       )
       (:goal
            (and (on block1 block3) (on block3 block5) (on block5 block7) (on_table block7 table) (on block2 block4) (on block4 block6) (on block6 block8) (on_table block8 table))
       )
)
